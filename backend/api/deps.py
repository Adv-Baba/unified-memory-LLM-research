"""FastAPI dependency helpers shared by every router."""

from __future__ import annotations

from fastapi import Request

from ..container import Container


def get_container(request: Request) -> Container:
    return request.app.state.container
