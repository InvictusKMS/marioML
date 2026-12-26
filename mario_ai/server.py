"""Loopback-only UI and range requests for the locally generated MP4s."""

import json
import mimetypes
import re
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import cv2

from mario_ai.config import ROOT

TEMPLATE = ROOT / "web" / "dist" / "index.html"


REQUEST_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    RuntimeError,
    cv2.error,
    ArithmeticError,
    AttributeError,
    IndexError,
    sqlite3.Error,
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, code, kind, length):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        if length is not None:
            self.send_header("Content-Length", str(length))
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; font-src data:; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )

    def send_json(self, data, code=200):
        raw = json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        self.headers_for(code, "application/json; charset=utf-8", len(raw))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)

    def stream_playback(self, packets):
        """One verified decision per line. An interrupted client releases the MKV."""

        def write(item):
            raw = json.dumps(
                item, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            self.wfile.write(raw.encode() + b"\n")

        with closing(packets):
            first = next(packets)  # Validate the range before sending success headers.
            self.headers_for(200, "application/x-ndjson; charset=utf-8", None)
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                write(first)
                for packet in packets:
                    write(packet)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except REQUEST_ERRORS as exc:
                # HTTP status is already committed. Preserve the last good frame.
                write({"error": str(exc)})

    def stream(self, path):
        if not path.is_file():
            return self.send_json({"error": "Файл не найден."}, 404)
        with path.open("rb") as file:
            total = file.seek(0, 2)
            start, end = 0, total - 1
            partial = self.headers.get("Range")
            if partial:
                match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", partial)
                if match and any(match.groups()):
                    left, right = match.groups()
                    if left:
                        start = int(left)
                        if right:
                            end = min(end, int(right))
                    else:
                        start = max(0, total - int(right))
                else:
                    start = total
                if start > end:
                    self.headers_for(416, "text/plain", 0)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
            kind = mimetypes.guess_type(path)[0] or "application/octet-stream"
            length = end - start + 1
            self.headers_for(206 if partial else 200, kind, length)
            self.send_header("Accept-Ranges", "bytes")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            if path.suffix not in (".mp4", ".html"):
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{path.name}"'
                )
            self.end_headers()
            if self.command == "HEAD":
                return
            file.seek(start)
            while length and (block := file.read(min(262144, length))):
                self.wfile.write(block)
                length -= len(block)

    def handle_request(self):
        studio = self.server.studio
        host = self.headers.get("Host")
        if host not in {
            f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")
        }:
            return self.send_json({"error": "Доступ только с этого компьютера."}, 403)
        url = urlsplit(self.path)
        if self.command == "POST":
            if (
                self.headers.get("Origin", f"http://{host}") != f"http://{host}"
                or self.headers.get("X-MarioML") != "studio"
            ):
                return self.send_json({"error": "Запрос не из панели."}, 403)
            size = int(self.headers.get("Content-Length", "0"))
            limit = (
                28_000_000
                if url.path == "/api/lab/model"
                else (512000 if url.path.startswith("/api/lab/") else 8192)
            )
            if not 0 < size <= limit:
                raise ValueError("Неверный размер запроса.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict) or not url.path.startswith("/api/"):
                raise ValueError("Неверный запрос.")
            action = url.path[5:]
            if action.startswith("lab/"):
                return self.send_json(studio.lab.post(action[4:], body))
            result = studio.stop() if action == "stop" else studio.launch(action, body)
            return self.send_json(result)
        if url.path in ("/", "/report.html"):
            return self.stream(TEMPLATE)
        if not url.path.startswith("/api/"):
            return self.send_json({"error": "Страница не найдена."}, 404)
        query = dict(parse_qsl(url.query, max_num_fields=16))
        result = (
            studio.lab.get(url.path[9:], query)
            if url.path.startswith("/api/lab/")
            else studio.get(url.path, query)
        )
        if url.path in ("/api/lab/playback", "/api/lab/comparison"):
            return self.stream_playback(result)
        if isinstance(result, bytes):
            self.headers_for(200, "application/octet-stream", len(result))
            self.send_header(
                "Content-Disposition", 'attachment; filename="marioML.npz"'
            )
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(result)
            return
        if isinstance(result, Path):
            return self.stream(result)
        self.send_json(result)

    def do_GET(self):
        try:
            self.handle_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except REQUEST_ERRORS as exc:
            self.send_json({"error": str(exc)}, 400)

    do_HEAD = do_GET
    do_POST = do_GET


def make_server(studio, port=8765):
    service = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    service.studio = studio
    return service
