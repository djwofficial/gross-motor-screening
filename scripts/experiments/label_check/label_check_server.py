"""Serve the label check page on this computer only and keep every answer in a file.

    python scripts/experiments/label_check/label_check_server.py reports/task3_label_check.html runs/labels/task3_check.json

GET / is the page; GET /answers returns the answers so far; POST /answers adds answers (an answer
sent again replaces the earlier one, nothing is ever removed). Without this server the page still
works as a plain file, but then the answers are only in that browser.
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8765
LOCK = threading.Lock()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def handler(page: Path, answers: Path):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self) -> bool:
            """Only this page may read or write answers, not another website."""
            port = self.server.server_address[1]
            hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (
                origin is None or origin.removeprefix("http://") in hosts
            )

        def do_GET(self):
            if not self.local():
                self.reply(403, b"", "text/plain")
            elif self.path == "/":
                self.reply(200, page.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/answers":
                with LOCK:
                    body = json.dumps(load(answers)).encode()
                self.reply(200, body, "application/json")
            else:
                self.reply(404, b"", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not self.local() or self.path != "/answers" or n > 1_000_000:
                self.reply(403, b"", "text/plain")
                return
            try:
                new = json.loads(self.rfile.read(n))
                if not all(isinstance(v, dict) and "a" in v for v in new.values()):
                    raise ValueError
            except (ValueError, AttributeError):
                self.reply(400, b"", "text/plain")
                return
            with LOCK:
                part = answers.with_suffix(".part")
                part.write_text(json.dumps({**load(answers), **new}, indent=1), encoding="utf-8")
                os.replace(part, answers)
            self.reply(200, b"{}", "application/json")

        def log_message(self, *_args):
            pass

    return Handler


def main(page: str, answers: str) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), handler(Path(page), Path(answers)))
    print(f"http://localhost:{PORT}  answers: {answers}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main(*sys.argv[1:3])
