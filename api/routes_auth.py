from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

router = APIRouter(prefix="/auth", tags=["Autenticación"])


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(body: LoginRequest, request: Request):
    mgr = request.app.state.session_mgr
    if not mgr.verify_credentials(body.username, body.password):
        raise HTTPException(status_code=401, detail="Usuario o contraseña incorrectos")

    token = mgr.create_session(body.username)
    resp = JSONResponse({"ok": True, "username": body.username, "token": token})
    resp.set_cookie(
        key="session",
        value=token,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return resp


@router.get("/me")
def me(request: Request):
    mgr = request.app.state.session_mgr
    token = mgr.extract_token_from_request(request)
    if mgr.enabled and not mgr.validate_token(token):
        raise HTTPException(status_code=401, detail="No autenticado")
    return {"authenticated": True, "username": mgr.username}


@router.post("/logout")
def logout(request: Request):
    mgr = request.app.state.session_mgr
    token = mgr.extract_token_from_request(request)
    mgr.revoke_token(token)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("session", path="/")
    return resp