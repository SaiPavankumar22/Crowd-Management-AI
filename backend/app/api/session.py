"""Exchange an API token for an HttpOnly session cookie."""
from fastapi import APIRouter, HTTPException, Request, Response

from .. import auth

router = APIRouter(tags=["session"])

@router.get("/api/session")
async def session_status(request: Request):
    role = auth.role_for(auth.token_from(request)) if auth.configured() else "operator"
    if role is None:
        raise HTTPException(401, "missing or invalid API token")
    return {"role": role, "actor": auth.actor_for(request)}

@router.post("/api/session")
async def login(request: Request, response: Response):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "body must be JSON")
    token = str(body.get("token") or "").strip() if isinstance(body, dict) else ""
    role = auth.role_for(token)
    if role is None:
        raise HTTPException(401, "invalid API token")
    response.set_cookie(
        auth.SESSION_COOKIE, token, httponly=True, samesite="strict",
        secure=request.url.scheme == "https", path="/")
    return {"ok": True, "role": role}

@router.delete("/api/session")
async def logout(response: Response):
    response.delete_cookie(auth.SESSION_COOKIE, path="/")
    return {"ok": True}
