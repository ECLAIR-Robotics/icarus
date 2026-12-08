"""Serve the latest annotated JPEG over HTTP."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread


class MjpegStream:
    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        self._condition = Condition()
        self._frame: bytes | None = None
        self._closed = False
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/":
                    page = (
                        b'<!doctype html><title>MARS lying-person detector</title>'
                        b'<img src="/video" alt="MARS live annotated video" '
                        b'style="max-width:100%;max-height:95vh">'
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                elif self.path == "/video":
                    stream._send_frames(self)
                else:
                    self.send_error(404)

        self._server = ThreadingHTTPServer((host, port), Handler)
        self.port = self._server.server_port
        Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()

    def publish(self, jpeg: bytes) -> None:
        with self._condition:
            self._frame = jpeg
            self._condition.notify_all()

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
