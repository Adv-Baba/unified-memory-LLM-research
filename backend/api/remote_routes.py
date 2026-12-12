"""Pairing info for the iOS/iPadOS app: token + LAN URLs (loopback callers only)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from ..core.remote_access import BONJOUR_TYPE, is_loopback, lan_addresses, remote_enabled

router = APIRouter()


def _info(request: Request, token: str) -> dict:
    s = request.app.state.container.settings
    enabled = remote_enabled(s.host)
    return {
        "enabled": enabled,
        "host": s.host,
        "port": s.port,
        "token": token,
        "bonjour_type": BONJOUR_TYPE,
        "urls": [f"http://{a}:{s.port}" for a in lan_addresses()] if enabled else [],
        "hint": None if enabled else "Start with TT_HOST=0.0.0.0 to allow iPhone/iPad connections.",
    }


@router.get("/api/remote")
def remote_info(request: Request) -> dict:
    if not is_loopback(request):
        raise HTTPException(403, "Pairing info is only available on this Mac")
    return _info(request, request.app.state.studio_tokens.get())


@router.post("/api/remote/rotate")
def rotate_token(request: Request) -> dict:
    if not is_loopback(request):
        raise HTTPException(403, "Pairing info is only available on this Mac")
    return _info(request, request.app.state.studio_tokens.rotate())
