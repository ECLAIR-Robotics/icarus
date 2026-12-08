"""Serve annotated video and detection distances over HTTP."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread
from time import monotonic
from typing import TypedDict


class ApproachStatus(TypedDict):
    state: str
    motion_detail: str
    last_motion: str | None
    target_xyz: tuple[float, float, float] | None
    distance_m: float | None


PAGE = b"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MARS lying-person detector</title>
<style>
  body { font: 16px system-ui, sans-serif; margin: 1rem; color: #171c21; background: #f5f7f8; }
  main { display: grid; grid-template-columns: minmax(0, 960px) 16rem; align-items: start; gap: 1rem; }
  img { display: block; width: 100%; height: auto; }
  aside { padding: 1rem; background: white; border: 1px solid #dce2e6;
          border-radius: 8px; font-variant-numeric: tabular-nums; }
  h1 { margin: 0 0 .5rem; font-size: 1.1rem; }
  p, ol { margin: .5rem 0 0; }
  @media (max-width: 720px) { main { grid-template-columns: minmax(0, 1fr); } }
</style>
<main>
  <img src="/video" alt="MARS live annotated video">
  <aside aria-labelledby="distance-heading">
    <section id="approach" hidden>
      <p>State <strong id="state"></strong></p>
      <p id="motion-detail" role="status"></p>
      <p id="last-motion" hidden></p>
      <p>Target distance <strong id="target-distance"></strong></p>
      <p>Target position in odom <strong id="target-position"></strong></p>
    </section>
    <h1 id="distance-heading">Camera depth</h1>
    <p id="status" role="status">Waiting for video.</p>
    <ol id="distances" hidden></ol>
  </aside>
</main>
<script>
  const status = document.getElementById('status');
  const distances = document.getElementById('distances');
  function render(message, values = []) {
    if (status.textContent !== message) status.textContent = message;
    distances.hidden = values.length === 0;
    distances.replaceChildren(...values.map(value => {
      const row = document.createElement('li');
      row.textContent = value === null ? 'Distance unavailable' : `${value.toFixed(2)} m`;
      return row;
    }));
  }
  async function refresh() {
    try {
      const response = await fetch('/status', { cache: 'no-store' });
      if (!response.ok) throw new Error('Status request failed');
      const { live, stereo, distances_m, approach } = await response.json();
      if (approach) {
        document.getElementById('approach').hidden = false;
        document.getElementById('state').textContent = approach.state;
        const detail = document.getElementById('motion-detail');
        if (detail.textContent !== approach.motion_detail) detail.textContent = approach.motion_detail;
        const lastMotion = document.getElementById('last-motion');
        lastMotion.hidden = !approach.last_motion;
        lastMotion.textContent = approach.last_motion || '';
        document.getElementById('target-distance').textContent = approach.distance_m === null
          ? 'Unavailable' : `${approach.distance_m.toFixed(2)} m`;
        document.getElementById('target-position').textContent = approach.target_xyz === null
          ? 'Unavailable' : `${approach.target_xyz.map(value => value.toFixed(2)).join(', ')} m`;
      }
      if (!live) render('Waiting for a fresh video frame.');
      else if (!stereo) render('Stereo depth is unavailable for this source.');
      else if (!distances_m.length) render('No lying people detected.');
      else render('Lying people', distances_m);
    } catch {
      document.getElementById('approach').hidden = true;
      render('Stream disconnected.');
    } finally {
      setTimeout(refresh, 500);
    }
  }
  refresh();
</script>
</html>
"""


class MjpegStream:
    def __init__(self, port: int, host: str = "127.0.0.1", *, stereo: bool = False) -> None:
        self._condition = Condition()
        self._frame: bytes | None = None
        self._distances_m: tuple[float | None, ...] = ()
        self._published_at = 0.0
        self._approach: ApproachStatus | None = None
        self._closed = False
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/":
                    self.send_body(PAGE, "text/html; charset=utf-8")
                elif self.path == "/video":
                    stream._send_frames(self)
                elif self.path == "/status":
                    with stream._condition:
                        live = stream._frame is not None and monotonic() - stream._published_at <= 5.0
                        distances_m = stream._distances_m if live else ()
                        approach = stream._approach
                    status = {"live": live, "stereo": stereo, "distances_m": distances_m}
                    if approach is not None:
                        status["approach"] = approach
                    payload = json.dumps(status)
                    self.send_body(payload.encode("utf-8"), "application/json")
                else:
                    self.send_error(404)

            def send_body(self, body: bytes, content_type: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
                if self.path != "/status" or code != 200:
                    super().log_request(code, size)

        self._server = ThreadingHTTPServer((host, port), Handler)
        self.port = self._server.server_port
        Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()

    def publish(self, jpeg: bytes, distances_m: list[float | None]) -> None:
        with self._condition:
            self._frame = jpeg
            self._distances_m = tuple(distances_m)
            self._published_at = monotonic()
            self._condition.notify_all()

    def update_approach(self, status: ApproachStatus) -> None:
        with self._condition:
            self._approach = status

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._server.shutdown()
        self._server.server_close()

    def _send_frames(self, handler: BaseHTTPRequestHandler) -> None:
        handler.connection.settimeout(5)
        try:
            handler.send_response(200)
            handler.send_header("Cache-Control", "no-store")
            handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            handler.end_headers()

            frame = None
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closed or self._frame is not frame)
                    if self._closed:
                        return
                    frame = self._frame
                if frame is not None:
                    header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n"
                    handler.wfile.write(header.encode("ascii") + frame + b"\r\n")
        except (ConnectionError, TimeoutError):
            return
