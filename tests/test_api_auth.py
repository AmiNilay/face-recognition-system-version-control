"""API-key authentication for the REST and WebSocket endpoints."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.api import create_app
from src.api.auth import ApiKeyAuth
from tests.test_api import InMemoryASGIClient

KEY = "k" * 40


def make_client(**kw):
    system = MagicMock()
    system.get_known_faces.return_value = ["Alice"]
    system.model_type, system.encoding_model = "hog", "large"
    system.anti_spoof.enabled = True
    system.vector_index.is_fitted.return_value = True
    return InMemoryASGIClient(create_app(system=system, db_manager=MagicMock(), **kw))


def get(client, path, headers=None):
    return client.request("GET", path, headers=[(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()])


def ws_connect(app, query=b"", headers=None):
    """Open /ws/stream in-memory; return the list of messages the app sent."""
    scope = {"type": "websocket", "asgi": {"version": "3.0"}, "scheme": "ws", "path": "/ws/stream",
             "raw_path": b"/ws/stream", "query_string": query, "root_path": "", "subprotocols": [],
             "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
             "server": ("testserver", 80), "client": ("127.0.0.1", 1), "state": {}}
    sent, inbox = [], [{"type": "websocket.connect"}]

    async def receive():
        return inbox.pop(0) if inbox else {"type": "websocket.disconnect", "code": 1000}

    async def send(msg):
        sent.append(msg)

    asyncio.run(app(scope, receive, send))
    return sent


class TestApiAuth(unittest.TestCase):
    def test_missing_and_wrong_key_rejected(self):
        c = make_client(require_auth=True, api_key=KEY)
        self.assertEqual(get(c, "/api/v1/health").status_code, 401)
        self.assertEqual(get(c, "/api/v1/health", {"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(get(c, "/api/v1/health", {"Authorization": "Bearer nope"}).status_code, 401)
        self.assertEqual(get(c, "/api/v1/attendance").status_code, 401)
        res = get(c, "/api/v1/health")
        self.assertEqual(res.headers.get("www-authenticate"), "ApiKey")

    def test_correct_key_accepted_both_ways(self):
        c = make_client(require_auth=True, api_key=KEY)
        self.assertEqual(get(c, "/api/v1/health", {"X-API-Key": KEY}).status_code, 200)
        self.assertEqual(get(c, "/api/v1/health", {"Authorization": f"Bearer {KEY}"}).status_code, 200)

    def test_post_endpoints_protected(self):
        c = make_client(require_auth=True, api_key=KEY)
        self.assertEqual(c.post_json("/api/v1/enroll", {"name": "X", "image_base64": "x"}).status_code, 401)
        self.assertEqual(c.post_json("/api/v1/verify", {"image_base64": "x"}).status_code, 401)

    def test_root_and_docs_stay_public(self):
        c = make_client(require_auth=True, api_key=KEY)
        for path in ("/", "/docs", "/openapi.json"):
            self.assertEqual(get(c, path).status_code, 200, path)

    def test_openapi_declares_api_key_scheme(self):
        schema = get(make_client(require_auth=True, api_key=KEY), "/openapi.json").json()
        self.assertEqual(schema["components"]["securitySchemes"]["ApiKeyAuth"]["name"], "X-API-Key")

    def test_auth_can_be_disabled(self):
        self.assertEqual(get(make_client(require_auth=False), "/api/v1/health").status_code, 200)

    def test_websocket_requires_key(self):
        app = create_app(system=MagicMock(), db_manager=MagicMock(), require_auth=True, api_key=KEY)
        denied = ws_connect(app)
        self.assertNotIn("websocket.accept", [m["type"] for m in denied])
        self.assertEqual([m for m in denied if m["type"] == "websocket.close"][0].get("code"), 1008)
        for ok in (ws_connect(app, headers={"X-API-Key": KEY}), ws_connect(app, query=f"api_key={KEY}".encode())):
            self.assertIn("websocket.accept", [m["type"] for m in ok])
        wrong = ws_connect(app, query=b"api_key=wrong")
        self.assertNotIn("websocket.accept", [m["type"] for m in wrong])

    def test_key_file_created_once_and_reused(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FRS_API_KEY", None)
            f = Path(d) / "sub" / ".api_key"
            a = ApiKeyAuth(enabled=True, key_file=f)
            k1 = a.key()
            self.assertTrue(a.key_was_created)
            self.assertGreaterEqual(len(k1), 32)
            b = ApiKeyAuth(enabled=True, key_file=f)
            self.assertEqual(b.key(), k1)
            self.assertFalse(b.key_was_created)

    def test_env_key_overrides_file_and_import_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"FRS_API_KEY": "e" * 40}):
            f = Path(d) / ".api_key"
            self.assertEqual(ApiKeyAuth(enabled=True, key_file=f).key(), "e" * 40)
            self.assertFalse(f.exists())
            ApiKeyAuth(enabled=True, key_file=f)  # constructing must not create the file
            self.assertFalse(f.exists())


class TestHealthWithRealIndex(unittest.TestCase):
    def test_vector_index_reports_fitted_state(self):
        import numpy as np
        from src.vector_index import VectorIndex
        idx = VectorIndex()
        self.assertFalse(idx.is_fitted())
        idx.build([np.zeros(128)], ["A"])
        self.assertTrue(idx.is_fitted())


if __name__ == "__main__":
    unittest.main()
