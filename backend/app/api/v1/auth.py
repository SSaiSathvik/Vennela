from fastapi import APIRouter, Depends, Header, Response
from sqlalchemy.orm import Session

from app.api.deps import CurrentAuth, auth_http_error, get_current_auth
from app.db.session import get_db
from app.modules.identity import service
from app.modules.identity.schemas import (
    LoginRequest,
    RefreshRequest,
    SetupRequest,
    TokenPair,
    UserOut,
)
from app.modules.identity.service import AuthError

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/setup-status")
def setup_status(db: Session = Depends(get_db)) -> dict:
    return {"setup_required": service.user_count(db) == 0}


@router.post("/setup", response_model=TokenPair, status_code=201)
def setup(body: SetupRequest, db: Session = Depends(get_db), user_agent: str | None = Header(None)):
    try:
        return service.create_first_user(db, body.username, body.password, user_agent)
    except AuthError as exc:
        raise auth_http_error(exc)


@router.post("/login", response_model=TokenPair)
def login(body: LoginRequest, db: Session = Depends(get_db), user_agent: str | None = Header(None)):
    try:
        return service.login(db, body.username, body.password, user_agent)
    except AuthError as exc:
        raise auth_http_error(exc)


@router.post("/refresh", response_model=TokenPair)
def refresh(body: RefreshRequest, db: Session = Depends(get_db), user_agent: str | None = Header(None)):
    try:
        return service.refresh(db, body.refresh_token, user_agent)
    except AuthError as exc:
        raise auth_http_error(exc)


@router.post("/logout", status_code=204)
def logout(auth: CurrentAuth = Depends(get_current_auth), db: Session = Depends(get_db)):
    service.logout(db, auth.user, auth.family_id)
    return Response(status_code=204)


@router.get("/me", response_model=UserOut)
def me(auth: CurrentAuth = Depends(get_current_auth)):
    return UserOut(id=auth.user.id, username=auth.user.username)
