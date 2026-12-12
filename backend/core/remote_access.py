"""Remote (LAN) access for the studio server — lets the iOS/iPadOS app reach the Mac sidecar safely.

Policy (SRP: authentication of studio-port traffic only; the OpenAI API server has its own API-key auth):
  * Loopback clients (127.0.0.1 / ::1) are trusted — the local React UI and the Mac app.
  * Any other client must present the studio pairing token via `Authorization: Bearer <token>`,
    `X-Studio-Token`, `?token=` (sets an HttpOnly cookie for browsers) or the `tt_studio_token` cookie.
  * `/health` stays open; `/v1/*` and `/custom/*` also accept a `tt-` API key (validated by those routes).
The token is generated once and stored 0600 in `<data_dir>/studio_token`.
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import shutil
import socket
import subprocess
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

log = logging.getLogger("tt.remote")

LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}
COOKIE = "tt_studio_token"
BONJOUR_TYPE = "_ttaistudio._tcp"


class StudioTokenStore:
    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "studio_token"

    def get(self) -> str:
        if self.path.exists():
            tok = self.path.read_text().strip()
            if tok:
                return tok
        return self.rotate()

    def rotate(self) -> str:
        tok = "tts-" + secrets.token_urlsafe(24)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(tok)
        return tok


def is_loopback(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in LOOPBACK


def _presented_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (request.headers.get("x-studio-token") or request.query_params.get("token")
            or request.cookies.get(COOKIE))


class RemoteAccessMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, store: StudioTokenStore):
        super().__init__(app)
        self.store = store

    async def dispatch(self, request: Request, call_next):
        if is_loopback(request) or request.url.path == "/health" or request.method == "OPTIONS":
            return await call_next(request)
        presented = _presented_token(request)
        expected = self.store.get()
        if presented and hmac.compare_digest(presented, expected):
            response = await call_next(request)
            if request.query_params.get("token"):
                response.set_cookie(COOKIE, expected, httponly=True, samesite="strict")
            return response
        if presented and presented.startswith("tt-") and request.url.path.startswith(("/v1/", "/custom/")):
            return await call_next(request)  # API-key auth is enforced by the OpenAI/custom routes
        return JSONResponse({"detail": "Studio token required for remote access"}, status_code=401)


def lan_addresses() -> list[str]:
    addrs: set[str] = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packets sent; picks the primary interface
            addrs.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(a for a in addrs if not a.startswith("127."))


class BonjourAdvertiser:
    """Advertises the studio on the LAN via macOS `dns-sd` so the iOS app can discover it."""

    def __init__(self, port: int, name: str = "Tt aiStudio"):
        self.port, self.name = port, name
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        exe = shutil.which("dns-sd")
        if not exe or os.environ.get("TT_DISABLE_BONJOUR") == "1":
            return
        try:
            self._proc = subprocess.Popen([exe, "-R", f"{self.name} ({socket.gethostname()})", BONJOUR_TYPE, "local",
                                           str(self.port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:  # best-effort
            log.warning("Bonjour advertisement failed: %s", e)

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = None


def remote_enabled(host: str) -> bool:
    return host not in ("127.0.0.1", "localhost", "::1")
