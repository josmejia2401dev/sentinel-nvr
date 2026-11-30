import hashlib
import hmac
import secrets
import time
from typing import Dict, Optional
from fastapi import Request
from database.connection import SQLiteConnectionManager
from domain.models import GlobalSettings


class SessionManager:
    def __init__(self, settings: GlobalSettings, conn_mgr: SQLiteConnectionManager):
        self._conn_mgr = conn_mgr
        self._auth_cfg = settings.auth or {}
        self.enabled: bool = bool(self._auth_cfg.get("enabled", True))
        self.username: str = str(self._auth_cfg.get("username", "admin"))
        self._password: str = str(self._auth_cfg.get("password", "admin"))
        self._ttl_sec: int = int(self._auth_cfg.get("session_ttl_hours", 24)) * 3600
        self._tokens: Dict[str, float] = {}

    def verify_credentials(self, username: str, password: str) -> bool:
        if not self.enabled:
            return True
        u_ok = hmac.compare_digest(username.encode("utf-8"), self.username.encode("utf-8"))
        p_ok = hmac.compare_digest(
            hashlib.sha256(password.encode("utf-8")).digest(),
            hashlib.sha256(self._password.encode("utf-8")).digest(),
        )
        return u_ok and p_ok

    def create_session(self, username: str) -> str:
        token = secrets.token_urlsafe(32)
        self._tokens[token] = time.time() + self._ttl_sec
        return token

    @staticmethod
    def extract_token_from_request(request: Request) -> Optional[str]:
        auth_header = request.headers.get("authorization") or request.headers.get("Authorization")
        if auth_header and auth_header.lower().startswith("bearer "):
            bearer = auth_header[7:].strip()
            if bearer:
                return bearer

        query_token = request.query_params.get("token")
        if query_token:
            return query_token.strip()

        cookie_token = request.cookies.get("session")
        if cookie_token:
            return cookie_token.strip()

        return None

    def validate_token(self, token: Optional[str]) -> bool:
        if not self.enabled:
            return True
        if not token:
            return False
        exp = self._tokens.get(token)
        if not exp:
            return False
        if time.time() > exp:
            self._tokens.pop(token, None)
            return False
        return True

    def revoke_token(self, token: Optional[str]) -> None:
        if token:
            self._tokens.pop(token, None)