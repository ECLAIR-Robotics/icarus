"""A small HTTP server for the browser control panel (web_ui.html): live state out over server-sent
events, commands in over POST. It runs in threads of the bridge process, so the bridge hands it
callables and keeps all simulation access on its own thread."""

import json
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco

PAGE = Path(__file__).with_name("web_ui.html")
STATE_HZ = 60.0
MAX_BODY_BYTES = 4096


# Groups MuJoCo draws by default: 1 is the robot's visual meshes, 2 the head and pole (hidden from the
# simulated cameras, not from people). Group 3 is collision boxes and group 0 the floor, which the page draws itself.
VIEW_GEOM_GROUPS = (1, 2)
VIEW_GEOM_TYPES = (int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_CAPSULE))


@dataclass(frozen=True)
class Scene:
    """What the page needs to draw the robot once; `geom_ids` order matches the per-frame poses."""

    description: bytes
    meshes: dict[int, bytes]
    geom_ids: list[int]


def _mesh_bytes(model: mujoco.MjModel, mesh: int) -> bytes:
    """uint32 vertex count, uint32 face count, float32 xyz vertices, uint32 triangle indices."""
    vert_adr, vert_num = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    face_adr, face_num = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    verts = model.mesh_vert[vert_adr : vert_adr + vert_num].astype("<f4")
    faces = model.mesh_face[face_adr : face_adr + face_num].astype("<u4")
    return struct.pack("<II", vert_num, face_num) + verts.tobytes() + faces.tobytes()


def describe_scene(model: mujoco.MjModel) -> Scene:
    geom_ids = [
        g
        for g in range(model.ngeom)
        if model.geom_group[g] in VIEW_GEOM_GROUPS
        and model.geom_type[g] in VIEW_GEOM_TYPES
        and model.geom_rgba[g, 3] > 0.0
    ]
    items, meshes = [], {}
    for g in geom_ids:
        item = {"rgba": model.geom_rgba[g].tolist(), "size": model.geom_size[g].tolist()}
        if int(model.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[g])
            meshes.setdefault(mesh, _mesh_bytes(model, mesh))
            item.update(type="mesh", mesh=mesh)
        else:
            item.update(type="capsule")  # the pole: radius size[0], half-length size[1], along local z
        items.append(item)
    return Scene(json.dumps({"items": items}).encode(), meshes, geom_ids)


def serve(
    port: int, get_state: Callable[[], dict], submit: Callable[[dict], None], scene: Scene
) -> ThreadingHTTPServer:
    """Start serving on `port`. `get_state` must be safe to call from any thread; `submit` receives
    each parsed command dict and is expected to queue it rather than act on it."""

    class Handler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True  # small state updates must not wait to be batched into a packet

        def log_message(self, *args) -> None:
            pass  # one line per request would drown the bridge's own output

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif self.path == "/events":
                self._stream_state()
            elif self.path == "/scene":
                self._send(200, "application/json", scene.description)
            elif self.path.startswith("/mesh/") and self.path[6:].isdigit() and int(self.path[6:]) in scene.meshes:
                self._send(200, "application/octet-stream", scene.meshes[int(self.path[6:])])
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            if self.path != "/api/command":
                self._send(404, "text/plain", b"not found")
                return
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY_BYTES:
                self._send(413, "text/plain", b"too large")
                return
            try:
                command = json.loads(self.rfile.read(length))
            except json.JSONDecodeError:
                self._send(400, "text/plain", b"bad json")
                return
            if not isinstance(command, dict):
                self._send(400, "text/plain", b"bad command")
                return
            submit(command)
            self._send(204, "text/plain", b"")

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream_state(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(f"data: {json.dumps(get_state())}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(1.0 / STATE_HZ)
            except (BrokenPipeError, ConnectionResetError):
                return  # the tab closed

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
