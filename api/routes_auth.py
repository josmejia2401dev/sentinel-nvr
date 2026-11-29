from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

router = APIRouter(prefix="/auth", tags=["Auth"])


class LoginPayload(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(body: LoginPayload, request: Request):
    sm = request.app.state.session_mgr
    if not sm.verify(body.username, body.password):
        raise HTTPException(status_code=401, detail="Usuario o contraseña incorrectos")
    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    resp = JSONResponse({"ok": True, "username": body.username})
    resp.set_cookie(
        key="session",
        value=sm.create_token(),
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
        max_age=sm.max_age,
    )
    return resp


@router.get("/me")
def me(request: Request):
    sm = request.app.state.session_mgr
    if not sm.validate_token(request.cookies.get("session")):
        raise HTTPException(status_code=401, detail="No autenticado")
    return {"authenticated": True, "username": sm.current_username}


@router.post("/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("session", path="/")
    return resp
