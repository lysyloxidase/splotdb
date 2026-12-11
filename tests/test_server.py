from concurrent.futures import ThreadPoolExecutor
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from splotdb.server import make_handler


class HttpApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        db_path = Path(cls.directory.name) / "api.sqlite"
        cls.handler = make_handler(db_path, token="test-token")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), cls.handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.handler.close_database()
        cls.directory.cleanup()

    def request_json(self, route, payload=None, token="test-token"):
        headers = {"Authorization": f"Bearer {token}"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        request = Request(
            self.base_url + route,
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers=headers,
            method="POST" if payload is not None else "GET",
        )
        with urlopen(request, timeout=3) as response:
            return json.load(response)

    def test_http_round_trip(self) -> None:
        self.assertEqual(self.request_json("/health")["status"], "ok")
        self.request_json("/collections", {"name": "api", "dimensions": 3})
        self.request_json("/documents", {
            "collection": "api", "id": "doc1", "text": "example", "embedding": [1, 0, 0]
        })
        matches = self.request_json("/search", {"collection": "api", "embedding": [1, 0, 0]})
        self.assertEqual(matches[0]["id"], "doc1")
        self.assertEqual(matches[0]["score"], 1.0)
        self.request_json("/indexes/hnsw", {"collection": "api", "m": 4, "ef_construction": 16})
        self.assertTrue(self.request_json("/indexes/hnsw?collection=api")["fresh"])
        approximate = self.request_json("/search/approx", {"collection": "api", "embedding": [1, 0, 0]})
        self.assertEqual(approximate[0]["id"], "doc1")
        lexical = self.request_json("/search/keyword", {"collection": "api", "query_text": "example"})
        self.assertEqual(lexical[0]["id"], "doc1")
        hybrid = self.request_json("/search/hybrid", {
            "collection": "api", "embedding": [1, 0, 0], "query_text": "example"
        })
        self.assertEqual(hybrid[0]["id"], "doc1")

    def test_rejects_invalid_token(self) -> None:
        with self.assertRaises(HTTPError) as error:
            self.request_json("/collections", token="wrong")
        self.assertEqual(error.exception.code, 401)
        error.exception.close()

    def test_hybrid_api_preserves_requested_lexical_result(self):
        self.request_json("/collections", {"name": "reserve", "dimensions": 3})
        for doc_id, text, vector in (("a", "vector", [1, 0, 0]), ("z", "keyword", [-1, 0, 0])):
            self.request_json("/documents", {"collection": "reserve", "id": doc_id,
                "text": text, "embedding": vector})
        result = self.request_json("/search/hybrid", {"collection": "reserve", "embedding": [1, 0, 0],
            "query_text": "keyword", "limit": 1, "vector_weight": 1,
            "expand_graph": False, "min_keyword_results": 1})
        self.assertEqual(result[0]["id"], "z")

    def test_rejects_cross_origin_and_non_json_requests(self):
        for extra, expected in (({"Origin": "https://example.org", "Content-Type": "application/json"}, 403),
                                ({"Content-Type": "text/plain"}, 415)):
            req = Request(self.base_url + "/collections", data=b'{"name":"bad","dimensions":3}',
                          headers={"Authorization": "Bearer test-token", **extra})
            with self.assertRaises(HTTPError) as error:
                urlopen(req, timeout=3)
            self.assertEqual(error.exception.code, expected)
            error.exception.close()

    def test_non_ascii_token_returns_unauthorized(self):
        with self.assertRaises(HTTPError) as error:
            self.request_json("/collections", token="b\u0142\u0119dny".encode().decode("latin1"))
        self.assertEqual(error.exception.code, 401)
        error.exception.close()

    def test_rejects_nonstandard_json_constants(self):
        req = Request(self.base_url + '/collections', data=b'{"name":"bad", "dimensions":3, "ignored":NaN}',
                      headers={'Authorization': 'Bearer test-token', 'Content-Type': 'application/json'})
        with self.assertRaises(HTTPError) as error:
            urlopen(req, timeout=3)
        self.assertEqual(error.exception.code, 400)
        error.exception.close()

    def test_unauthenticated_api_rejects_foreign_or_malformed_host(self):
        with tempfile.TemporaryDirectory() as td:
            handler = make_handler(Path(td) / 'local.db')
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}/health'
                with urlopen(url, timeout=3) as response:
                    self.assertEqual(response.status, 200)
                for host, status in (('example.org', 403), ('[invalid', 400)):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(url, headers={'Host': host}), timeout=3)
                    self.assertEqual(error.exception.code, status)
                    error.exception.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                handler.close_database()

    def test_concurrent_requests_are_serialized_safely(self) -> None:
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: self.request_json("/collections"), range(20)))
        self.assertEqual(len(responses), 20)
        self.assertTrue(all(isinstance(response, list) for response in responses))


if __name__ == "__main__":
    unittest.main()
