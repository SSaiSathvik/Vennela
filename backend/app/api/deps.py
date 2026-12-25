from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.modules.identity import service
from app.modules.identity.service import AuthError

_bearer = HTTPBearer(auto_error=False)


def auth_http_error(exc: AuthError) -> HTTPException:
    headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else None
    return HTTPException(status_code=exc.status, detail=exc.message, headers=headers)


class CurrentAuth:
    def __init__(self, user: User, family_id: str):
        self.user = user
        self.family_id = family_id


def get_current_auth(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> CurrentAuth:
    if creds is None:
        raise auth_http_error(AuthError("Not authenticated"))
    try:
        user, family_id = service.authenticate_access_token(db, creds.credentials)
    except AuthError as exc:
        raise auth_http_error(exc)
    return CurrentAuth(user, family_id)
