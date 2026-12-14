#!/usr/bin/env python3
"""Read-only, loopback-only bridge for a single explicitly selected trace file."""
from __future__ import annotations
import argparse
import json
import re
import stat
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

MAX_BATCH_BYTES = 65536
KEYS = {"schema", "request_id", "elapsed_ns", "event", "source", "status", "reason"}
SOURCES = {"trigger", "impulse", "lattice", "resonance", "equilibrium", "annealing"}
STATUSES = {"resolved", "unsupported", "ambiguous", "invalid", "budget_exceeded", "failed"}
REASONS = {"no_provider", "ambiguous_providers", "executor_unavailable", "duplicate_executor", "capability_mismatch"}
PHASES = {"parse_started", "parsed", "parse_rejected", "evaluation_started", "evaluated", "evaluation_rejected"}
EVENTS = {"request_received", "provider_selected", "executor_validated", "invoked", "completed", "rejected"} | PHASES


def validated_record(raw: bytes) -> dict:
    if len(raw) > 2048:
        raise ValueError("Trace record exceeds schema limit")
    item = json.loads(raw)
    if not isinstance(item, dict) or set(item) != KEYS or item["schema"] != 1:
        raise ValueError("Unsupported trace schema")
    for name, limit in [("request_id", 20), ("elapsed_ns", 39)]:
        value = item[name]
        if not isinstance(value, str) or not re.fullmatch(rf"[0-9]{{1,{limit}}}", value):
            raise ValueError("Invalid trace integer")
    event, source, status, reason = (item[k] for k in ("event", "source", "status", "reason"))
    if not isinstance(event, str) or event not in EVENTS:
        raise ValueError("Unknown event")
    for value, domain in [(source, SOURCES), (status, STATUSES), (reason, REASONS)]:
        if value is not None and (not isinstance(value, str) or value not in domain):
            raise ValueError("Unknown trace enum")
    if (event in {"request_received", "rejected"}) != (source is None):
        raise ValueError("Invalid event source")
    if (event == "completed") != (status is not None) or (event == "rejected") != (reason is not None):
        raise ValueError("Invalid completion or rejection")
    if event in PHASES and source != "impulse":
        raise ValueError("Unsupported phase source")
    return item


def read_events(path: Path, cursor: int, previous_stream: str) -> dict:
    try:
        with path.open("rb") as f:
            import os
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Trace must be a regular file")
            stream = f"{info.st_dev}:{info.st_ino}"
            reset = stream != previous_stream or cursor > info.st_size
            if reset:
                cursor = 0
            f.seek(cursor)
            chunk = f.read(MAX_BATCH_BYTES)
            end = chunk.rfind(b"\n") + 1
            if end == 0 and len(chunk) == MAX_BATCH_BYTES:
                raise ValueError("No complete bounded record in trace batch")
            records = [validated_record(line) for line in chunk[:end].splitlines() if line.strip()]
            return {"stream": stream, "next": cursor + end, "events": records, "waiting": False, "reset": reset}
    except FileNotFoundError:
        return {"stream": "", "next": 0, "events": [], "waiting": True, "reset": bool(previous_stream)}


def make_handler(trace: Path, atlas: Path):
    # Explicit allowlist only; never expose a repository or trace directory.
    output = atlas.parent
    research = output.parent.parent
    pages = {
        "/": atlas,
        "/Neural-Excitation.html": atlas,
        "/Interaction-Chamber.html": output / "Interaction-Chamber.html",
        "/Syntheris-Observatory.html": output / "Syntheris-Observatory.html",
        "/performance/dashboard/index.html": research / "performance/dashboard/index.html",
        "/performance/dashboard/recurrent.html": research / "performance/dashboard/recurrent.html",
    }
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json_reply(self, code, item):
            self.reply(code, json.dumps(item, separators=(",", ":")).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            # Reject non-loopback Host headers (including DNS-rebinding attempts).
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host", "").lower() not in allowed:
                self.json_reply(403, {"error": "Loopback host required"})
                return
            url = urlsplit(self.path)
            if url.path == "/api/events":
                try:
                    query = parse_qs(url.query, keep_blank_values=True, max_num_fields=4)
                    raw_cursor = query.get("cursor", ["0"])[0]
                    stream = query.get("stream", [""])[0]
                    if not re.fullmatch(r"[0-9]{1,16}", raw_cursor) or len(stream) > 80:
                        raise ValueError("Invalid stream cursor")
                    self.json_reply(200, read_events(trace, int(raw_cursor), stream))
                except (ValueError, OSError, UnicodeError, TypeError):
                    self.json_reply(422, {"error": "Trace could not be read or does not match Spectroscopy schema v1"})
                return
            if url.path in pages:
                try:
                    self.reply(200, pages[url.path].read_bytes(), "text/html; charset=utf-8")
                except OSError:
                    self.reply(404, b"Observatory page not installed", "text/plain; charset=utf-8")
            else:
                self.reply(404, b"Not found", "text/plain; charset=utf-8")

        def log_message(self, fmt, *args):
            # Don't spam the terminal with periodic event polling.
            if not self.path.startswith("/api/events?"):
                super().log_message(fmt, *args)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path, help="One NDJSON file created by the CLI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--atlas", type=Path, default=Path(__file__).resolve().parent.parent / "output/Neural-Excitation.html")
    args = parser.parse_args()
    trace, atlas = args.trace.expanduser().resolve(), args.atlas.expanduser().resolve()
    if trace.exists() and not trace.is_file():
        parser.error("Trace must be a regular file")
    if not atlas.is_file():
        parser.error("Neural Excitation HTML is missing")
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(trace, atlas)) as server:
        print(f"Neural Excitation Observatory: http://127.0.0.1:{server.server_port}/", flush=True)
        print("Click Connect live. Only the explicitly selected trace is read. Ctrl+C stops the bridge.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
