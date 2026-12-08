"""Browser UI for debugging the vision RL pipeline (vision_env.py + train.py --task vision).

    python debug_ui/server.py [--root $SCRATCH/icarus_vision_runs] [--port 8890] [--host 0.0.0.0]

Serves index.html and a small JSON API over the run directories under --root (each run is a
train.py log dir: TensorBoard events, vision_spec.json, debug/ dumps, real_debug/,
people_gallery/). Read-only. Every request needs the access token printed at start-up (also
written to <root>/debug_ui_token), passed as ?token=... once; the page keeps it.

From a laptop, tunnel through the login node to the compute node running this:
    ssh -N -L 8890:<node>:8890 <user>@stampede3.tacc.utexas.edu      then open http://localhost:8890/?token=...
"""

import argparse
import json
import mimetypes
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
_scalar_cache: dict[str, tuple[float, dict]] = {}


def runs(root: Path) -> list[dict]:
    out = []
    for spec in sorted(root.glob("**/vision_spec.json")):
        d = spec.parent
        ckpts = sorted(d.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        dumps = sorted((d / "debug").glob("step_*")) if (d / "debug").exists() else []
        out.append({"run": str(d.relative_to(root)), "modified": max((p.stat().st_mtime for p in d.glob("events.*")), default=spec.stat().st_mtime),
                    "checkpoints": [p.name for p in ckpts][-5:], "dumps": len(dumps)})  # fmt: skip
    return sorted(out, key=lambda r: -r["modified"])


def scalars(run_dir: Path) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = sorted(run_dir.glob("events.*"))
    if not events:
        return {}
    key = str(run_dir)
    mtime = max(p.stat().st_mtime for p in events)
    if key in _scalar_cache and _scalar_cache[key][0] == mtime:
        return _scalar_cache[key][1]
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    data = {}
    for tag in acc.Tags().get("scalars", []):
        ev = acc.Scalars(tag)
        stride = max(1, len(ev) // 1500)
        data[tag] = [[e.step, round(e.value, 6)] for e in ev[::stride]]
    _scalar_cache[key] = (mtime, data)
    return data


class Handler(BaseHTTPRequestHandler):
    root: Path
    token: str

    def log_message(self, fmt: str, *args) -> None:  # quieter
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:  # noqa: ANN001
        self._send(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).encode(), "application/json", code)

    def _path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise PermissionError(rel)
        return p

    def do_GET(self) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        cookie = self.headers.get("Cookie", "")
        if q.get("token") != self.token and f"icarus_token={self.token}" not in cookie:
            return self._send(b"forbidden: open the URL with ?token=... printed by the server", "text/plain", 403)
        try:
            if url.path in ("/", "/index.html"):
                body = (HERE / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Set-Cookie", f"icarus_token={self.token}; Path=/; SameSite=Strict; HttpOnly")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            if url.path == "/api/runs":
                return self._json(runs(self.root))
            if url.path == "/api/spec":
                return self._json(json.loads((self._path(q["run"]) / "vision_spec.json").read_text()))
            if url.path == "/api/scalars":
                return self._json(scalars(self._path(q["run"])))
            if url.path == "/api/dumps":
                d = self._path(q["run"]) / "debug"
                return self._json([p.name for p in sorted(d.glob("step_*"))] if d.exists() else [])
            if url.path == "/api/dump":
                return self._json(json.loads((self._path(q["run"]) / "debug" / q["dump"] / "index.json").read_text()))
            if url.path == "/api/episode":
                d = self._path(q["run"]) / "debug" / q["dump"] / q["ep"]
                return self._json(json.loads((d / "episode.json").read_text()))
            if url.path == "/api/frame":
                d = self._path(q["run"]) / "debug" / q["dump"] / q["ep"]
                z = np.load(d / "frames.npz")
                k = int(q["k"])
                return self._json({"probs": z["probs"][k].astype(float).round(4), "features": z["features"][k].astype(float).round(4)})
            if url.path == "/api/sim_features":
                f = self._path(q["run"]) / "debug" / q["dump"] / "sim_features.npz"
                if not f.exists():
                    return self._json({})
                z = np.load(f)
                return self._json({k: z[k].astype(float).round(4) for k in z.files})
            if url.path == "/api/real":
                return self._json(json.loads((self._path(q["run"]) / "real_debug" / "index.json").read_text()))
            if url.path == "/api/real_frame":
                z = np.load(self._path(q["run"]) / "real_debug" / f"{q['capture']}.npz")
                k = int(q["index"])
                return self._json({"probs": z["probs"][k].astype(float).round(4), "features": z["features"][k].astype(float).round(4)})
            if url.path == "/api/people":
                return self._json(json.loads((self._path(q["run"]) / "people_gallery" / "index.json").read_text()))
            if url.path == "/file":
                p = self._path(q["path"])
                return self._send(p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            return self._send(b"not found", "text/plain", 404)
        except FileNotFoundError as e:
            return self._json({"error": f"missing: {e.filename}"}, 404)
        except PermissionError:
            return self._send(b"forbidden path", "text/plain", 403)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("SCRATCH", ".")) / "icarus_vision_runs")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    token_file = args.root / "debug_ui_token"
    if token_file.exists():
        token = token_file.read_text().strip()
    else:
        token = secrets.token_urlsafe(16)
        token_file.write_text(token)
        token_file.chmod(0o600)
    Handler.root, Handler.token = args.root, token
    host = os.uname().nodename.split(".")[0]
    print(f"debug UI on {host}:{args.port}, runs under {args.root}", flush=True)
    print(f"  from your laptop: ssh -N -L {args.port}:{host}:{args.port} $USER@stampede3.tacc.utexas.edu", flush=True)
    print(f"  then open:        http://localhost:{args.port}/?token={token}", flush=True)
    (args.root / "debug_ui_address").write_text(f"{host}:{args.port} {time.ctime()}\n")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
