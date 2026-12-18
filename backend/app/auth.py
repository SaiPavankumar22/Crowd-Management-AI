"""API authentication with two roles: operator and viewer.

The token travels in the Authorization or X-API-Key header, or in an HttpOnly
session cookie set by POST /api/session. It is never read from the query string,
so it cannot reach access logs or browser history.
"""
from __future__ import annotations

import hmac
from urllib.parse import urlsplit

from fastapi import Request

from . import config

SESSION_COOKIE = "godavari_session"

# /api/session is where a token is exchanged for the cookie, so the route
# itself is reachable without one; it validates the token in its handler.
PUBLIC_PATHS = {"/", "/index.html", "/api/health", "/api/session"}
PUBLIC_PREFIXES = ("/static/",)
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")

def configured() -> bool:
    return not config.AUTH_DISABLED and bool(
        config.AUTH_OPERATOR_TOKEN or config.AUTH_VIEWER_TOKEN)

def is_public(path: str) -> bool:
    return path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES)

def token_from(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    key = request.headers.get("x-api-key", "").strip()
    if key:
        return key
    return (request.cookies.get(SESSION_COOKIE) or "").strip()

def role_for(token: str) -> str | None:
    if not token:
        return None
    if config.AUTH_OPERATOR_TOKEN and hmac.compare_digest(
            token, config.AUTH_OPERATOR_TOKEN):
        return "operator"
    if config.AUTH_VIEWER_TOKEN and hmac.compare_digest(
            token, config.AUTH_VIEWER_TOKEN):
        return "viewer"
    return None

def actor_for(request: Request) -> str:
    """Audit name for the authenticated caller; the client cannot set it."""
    role = getattr(request.state, "auth_role", None)
    if role == "viewer":
        return config.AUTH_VIEWER_NAME
    if role == "operator":
        return config.AUTH_OPERATOR_NAME
    return config.AUTH_OPERATOR_NAME if not configured() else "unknown"

def origin_allowed(origin: str | None, host: str | None) -> bool:
    """True when Origin is absent (non-browser client) or matches this host."""
    if not origin:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host_only = (host or "").rsplit(":", 1)[0].strip("[]").lower()
    return parsed.netloc.lower() == (host or "").lower() or \
        parsed.hostname.lower() in {h.lower() for h in config.ALLOWED_HOSTS} or \
        parsed.hostname.lower() == host_only

async def _deny(send, status: int, detail: str):
    body = ('{"detail": "%s"}' % detail).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                            (b"www-authenticate", b"Bearer")]})
    await send({"type": "http.response.body", "body": body})

class ApiAuthMiddleware:
    """ASGI middleware: authenticate before any route sees the request."""

    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.application(scope, receive, send)
        method = scope.get("method", "GET").upper()
        headers = dict(scope.get("headers", []))
        if method not in SAFE_METHODS and not origin_allowed(
                (headers.get(b"origin") or b"").decode("latin-1"),
                (headers.get(b"host") or b"").decode("latin-1")):
            return await _deny(send, 403, "cross-origin request not allowed")
        if not configured():
            return await self.application(scope, receive, send)
        path = scope.get("path", "")
        if is_public(path):
            return await self.application(scope, receive, send)

        role = role_for(token_from(Request(scope)))
        if role is None:
            return await _deny(send, 401, "missing or invalid API token")
        if method not in SAFE_METHODS and role != "operator":
            return await _deny(send, 403, "operator token required")
        scope.setdefault("state", {})["auth_role"] = role
        return await self.application(scope, receive, send)
