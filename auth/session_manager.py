import base64
import hashlib
import hmac
import time
from typing import Optional
from fastapi import Request
from database.connection import SQLiteConnectionManager


class SessionManager:
    def __init__(self, settings, conn_mgr: SQLiteConnectionManager):
        self.conn_mgr = conn_mgr
        auth_cfg = settings.auth
        self.enabled = auth_cfg.get("enabled", True)
        self.secret = auth_cfg.get("session_secret", "sentinel_sec").encode("utf-8")
        self.max_age = auth_cfg.get("session_max_age_hours", 24) * 3600
        self.current_username = None

    def verify(self, u: str, p: str) -> bool:
        if not self.enabled:
            return True
        conn = self.conn_mgr.get_connection()
        row = conn.execute(
            "SELECT password_hash FROM users WHERE username = ? AND is_active = 1", (u,)
        ).fetchone()
        if not row:
            return False
        salt = b"sentinel"
        pwd_hash = hashlib.pbkdf2_hmac("sha256", p.encode(), salt, 100000).hex()
        if hmac.compare_digest(row["password_hash"], pwd_hash):
            self.current_username = u
            return True
        return False

    def create_token(self) -> str:
        payload = f"{self.current_username}:{int(time.time()) + self.max_age}".encode("utf-8")
        sig = hmac.new(self.secret, payload, hashlib.sha256).digest()
        return base64.urlsafe_b64encode(payload + b"." + sig).decode("utf-8")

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
        try:
            payload, sig = base64.urlsafe_b64decode(token.encode("utf-8")).rsplit(b".", 1)
            if not hmac.compare_digest(
                sig, hmac.new(self.secret, payload, hashlib.sha256).digest()
            ):
                return False
            if int(time.time()) > int(payload.decode("utf-8").split(":")[1]):
                return False
            self.current_username = payload.decode("utf-8").split(":")[0]
            return True
        except Exception:
            return False