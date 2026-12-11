"""Small JSON REST interface for local use; no third-party packages needed."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .core import SplotDB


MAX_REQUEST_BYTES = 2 * 1024 * 1024


def make_handler(path: str | Path, token: str | None = None) -> type[BaseHTTPRequestHandler]:
    # A single protected connection preserves the in-memory HNSW cache across
    # HTTP requests. Requests serialize at the DB boundary for correctness.
    database = SplotDB(path, allow_cross_thread=True)
    database_lock = threading.RLock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "SplotDB/0.3"

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(15)

        @classmethod
        def close_database(cls) -> None:
            with database_lock:
                database.close()

        def _send(self, code: int, data: dict[str, Any] | list[Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(encoded)

        def _allowed(self) -> bool:
            supplied = self.headers.get("Authorization", "")
            if token is not None and not secrets.compare_digest(supplied.encode("utf-8"), f"Bearer {token}".encode("utf-8")):
                self._send(401, {"error": "Unauthorized"})
                return False
            host = self.headers.get("Host", "")
            try:
                hostname = urlsplit("//" + host).hostname
            except ValueError:
                self._send(400, {"error": "Invalid Host header"})
                return False
            # Local unauthenticated API must not be reachable via DNS rebinding.
            if token is None and hostname not in ("127.0.0.1", "localhost", "::1"):
                self._send(403, {"error": "Local requests only"})
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{host}":
                self._send(403, {"error": "Cross-origin requests are not allowed"})
                return False
            return True

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length") from exc
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError("JSON body must be between 1 byte and 2 MiB")
            try:
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete JSON body")
                def reject_constant(value):
                    raise ValueError(f"Invalid JSON constant: {value}")
                value = json.loads(raw, parse_constant=reject_constant)
            except (ValueError, UnicodeError) as exc:
                raise ValueError("Invalid JSON body") from exc
            if not isinstance(value, dict):
                raise ValueError("JSON body must be an object")
            return value

        def _handle(self, method: str) -> None:
            if not self._allowed():
                return
            try:
                target = urlsplit(self.path)
            except ValueError:
                self._send(400, {"error": "Invalid request target"})
                return
            route = target.path
            query = {key: values[0] for key, values in parse_qs(target.query).items()}
            if method == "GET" and route == "/health":
                self._send(200, {"status": "ok", "engine": "splotdb", "version": "0.3.0"})
                return

            try:
                if method in ("POST", "DELETE"):
                    if self.headers.get_content_type() != "application/json":
                        self._send(415, {"error": "Required application/json"})
                        return
                    if self.headers.get("Transfer-Encoding"):
                        raise ValueError("Transfer-Encoding is not supported")
                body = self._read_json() if method in ("POST", "DELETE") else {}
                with database_lock:
                    db = database
                    if method == "GET" and route == "/collections":
                        result = db.list_collections()
                    elif method == "GET" and route == "/documents":
                        result = db.get(query["collection"], query["id"])
                    elif method == "GET" and route == "/neighbors":
                        result = db.neighbors(query["collection"], query["id"], query.get("direction", "both"))
                    elif method == "GET" and route == "/stats":
                        result = db.stats(query["collection"])
                    elif method == "GET" and route == "/indexes/hnsw":
                        result = db.hnsw_status(query["collection"])
                    elif method == "POST" and route == "/collections":
                        result = db.create_collection(body["name"], body["dimensions"], body.get("embedding_space"))
                    elif method == "POST" and route == "/documents":
                        result = db.upsert(body["collection"], body["id"], body["text"], body["embedding"], body.get("metadata"),
                                           embedding_space=body.get("embedding_space"))
                    elif method == "POST" and route == "/search":
                        result = db.search(body["collection"], body["embedding"], body.get("limit", 5), body.get("where"), body.get("min_score", -1.0),
                                           embedding_space=body.get("embedding_space"))
                    elif method == "POST" and route == "/search/approx":
                        result = db.search_approx(body["collection"], body["embedding"], body.get("limit", 5), body.get("ef_search", 64), body.get("where"),
                                                  embedding_space=body.get("embedding_space"))
                    elif method == "POST" and route == "/search/keyword":
                        result = db.search_keyword(body["collection"], body["query_text"], body.get("limit", 5), body.get("where"))
                    elif method == "POST" and route == "/search/hybrid":
                        result = db.search_hybrid(body["collection"], body["embedding"], body["query_text"],
                                                  body.get("limit", 5), body.get("where"), body.get("vector_weight", 0.7),
                                                  body.get("graph_weight", 0.0), body.get("expand_graph", True),
                                                  body.get("ef_search", 64), body.get("min_keyword_results", 0),
                                                  embedding_space=body.get("embedding_space"))
                    elif method == "POST" and route == "/indexes/hnsw":
                        result = db.build_hnsw(body["collection"], body.get("m", 16), body.get("ef_construction", 100), body.get("seed", 42))
                    elif method == "POST" and route == "/links":
                        result = db.connect(body["collection"], body["source_id"], body["target_id"], body["relation"], body.get("properties"))
                    elif method == "DELETE" and route == "/documents":
                        result = {"deleted": db.delete(body["collection"], body["id"])}
                    else:
                        self._send(404, {"error": "Unknown endpoint"})
                        return
                self._send(200, result)
            except KeyError as exc:
                # Missing JSON/query parameter or missing collection/document.
                self._send(404 if "Unknown" in str(exc) else 400, {"error": str(exc)})
            except TimeoutError:
                self._send(408, {"error": "Request body timed out"})
            except (ValueError, TypeError, sqlite3.IntegrityError) as exc:
                self._send(400, {"error": str(exc)})
            except (LookupError, RuntimeError) as exc:
                self._send(409, {"error": str(exc)})
            except Exception:
                self.log_exception()
                self._send(500, {"error": "Internal server error"})

        def log_exception(self) -> None:
            import traceback
            traceback.print_exc()

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_DELETE(self) -> None:
            self._handle("DELETE")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local SplotDB JSON API")
    parser.add_argument("--db", default="splot.db", help="Path to the SQLite database")
    parser.add_argument("--host", default="127.0.0.1", help="Default is localhost only")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", help="Bearer token (required outside localhost)")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        parser.error("A --token is required when binding outside localhost")

    handler = make_handler(args.db, args.token)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"SplotDB listening on http://{args.host}:{server.server_port}; database={args.db}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SplotDB")
    finally:
        server.server_close()
        handler.close_database()


if __name__ == "__main__":
    main()
