"""
API-key authentication for the REST and WebSocket endpoints.
Module: src/api/auth.py

Every endpoint except the root info page (`/`) and the documentation pages requires a
secret key, sent as `X-API-Key: <key>` or `Authorization: Bearer <key>`. WebSocket
clients may also pass `?api_key=<key>` because browsers cannot set headers on a socket.

Key source, first match wins:
  1. the `api_key` argument given to create_app (tests, embedding)
  2. the FRS_API_KEY environment variable
  3. the key file data/.api_key, created with a random 256-bit key on first use

The key is resolved lazily (on the first protected request), so merely importing
`src.api` never writes a file. Disable with `api.require_auth: false` in config.yaml
(not recommended).
"""

import os
import secrets
from pathlib import Path
from typing import Optional, Tuple

from fastapi import HTTPException, WebSocketException, status
from starlette.requests import HTTPConnection

from src import paths
from src.utils import load_config

API_KEY_ENV = "FRS_API_KEY"
HEADER_NAME = "X-API-Key"


class ApiKeyAuth:
    """Resolves the API key and checks incoming connections against it."""

    def __init__(self, enabled: Optional[bool] = None, api_key: Optional[str] = None,
                 key_file: Optional[Path] = None):
        if enabled is None:
            api_cfg = (load_config().get("api") or {})
            enabled = bool(api_cfg.get("require_auth", True))
        self.enabled = bool(enabled)
        self.key_file = Path(key_file) if key_file else paths.DATA_DIR / ".api_key"
        self._key = api_key or None
        self.key_was_created = False

    # ------------------------------------------------------------------ key
    def key(self) -> str:
        """Return the active key, creating the key file on first use."""
        if self._key:
            return self._key
        env = os.environ.get(API_KEY_ENV, "").strip()
        if env:
            self._key = env
            return env
        try:
            existing = self.key_file.read_text(encoding="utf-8").strip()
        except OSError:
            existing = ""
        if len(existing) >= 32:
            self._key = existing
            return existing
        self._key = secrets.token_urlsafe(32)
        self.key_file.parent.mkdir(parents=True, exist_ok=True)
        self.key_file.write_text(self._key, encoding="utf-8")
        try:
            os.chmod(self.key_file, 0o600)
        except OSError:
            pass
        self.key_was_created = True
        return self._key

    # ---------------------------------------------------------------- check
    @staticmethod
    def _presented(conn: HTTPConnection) -> Optional[str]:
        header = conn.headers.get(HEADER_NAME)
        if header:
            return header.strip()
        bearer = conn.headers.get("authorization", "")
        if bearer.lower().startswith("bearer "):
            return bearer[7:].strip()
        if conn.scope.get("type") == "websocket":
            return conn.query_params.get("api_key")
        return None

    def is_valid(self, conn: HTTPConnection) -> bool:
        presented = self._presented(conn)
        return bool(presented) and secrets.compare_digest(
            presented.encode("utf-8"), self.key().encode("utf-8")
        )

    def dependency(self):
        """FastAPI dependency enforcing the key on HTTP and WebSocket routes."""
        async def require_api_key(conn: HTTPConnection):
            if not self.enabled:
                return
            if conn.scope.get("type") == "http" and conn.url.path == "/":
                return  # public root info page
            if self.is_valid(conn):
                return
            if conn.scope.get("type") == "websocket":
                raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION,
                                         reason="Invalid or missing API key")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key. Send it as the X-API-Key header.",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        return require_api_key


def add_openapi_security(app) -> None:
    """Show an 'Authorize' button in Swagger UI for the X-API-Key header."""
    original = app.openapi

    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        schema = original()
        schema.setdefault("components", {}).setdefault("securitySchemes", {})["ApiKeyAuth"] = {
            "type": "apiKey", "in": "header", "name": HEADER_NAME,
        }
        schema["security"] = [{"ApiKeyAuth": []}]
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi


def announce_key(auth: ApiKeyAuth) -> Tuple[str, Optional[str]]:
    """For the server banner: (human message, key to print or None). Prints a key only when new."""
    if not auth.enabled:
        return "API authentication is DISABLED (api.require_auth: false).", None
    key = auth.key()
    if auth.key_was_created:
        return f"New API key created and saved to {auth.key_file}", key
    if os.environ.get(API_KEY_ENV, "").strip():
        return f"API key taken from the {API_KEY_ENV} environment variable.", None
    return f"API key required. It is stored in {auth.key_file}", None
