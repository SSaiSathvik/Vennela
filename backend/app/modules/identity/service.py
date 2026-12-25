from datetime import timedelta
from functools import lru_cache

import jwt
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core import security
from app.core.config import get_settings
from app.db.models import AuditLog, AuthSession, User, new_id, utcnow


class AuthError(Exception):
    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.message = message
        self.status = status


@lru_cache
def _dummy_hash() -> str:
    # Used to keep login timing similar when the username does not exist.
    return security.hash_password("timing-equalisation-only")


def audit(db: Session, action: str, user_id: str | None = None, detail: str | None = None) -> None:
    db.add(AuditLog(user_id=user_id, action=action, detail=detail))


def user_count(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(User)) or 0


def _issue_tokens(db: Session, user: User, family_id: str, user_agent: str | None) -> dict:
    s = get_settings()
    refresh = security.new_refresh_token()
    db.add(
        AuthSession(
            user_id=user.id,
            family_id=family_id,
            token_hash=security.hash_token(refresh),
            user_agent=(user_agent or "")[:255] or None,
            expires_at=utcnow() + timedelta(days=s.refresh_token_days),
        )
    )
    return {
        "access_token": security.create_access_token(user.id, family_id),
        "refresh_token": refresh,
        "token_type": "bearer",
        "expires_in": s.access_token_minutes * 60,
    }


def create_first_user(db: Session, username: str, password: str, user_agent: str | None) -> dict:
    """First-run setup. Single-user system.

    The count check is only a fast path; the real guarantee is the UNIQUE `singleton`
    column, so two racing requests cannot both succeed (the loser gets 403).
    """
    if user_count(db) > 0:
        raise AuthError("Setup already completed", 403)
    try:
        user = User(username=username.lower(), password_hash=security.hash_password(password))
        db.add(user)
        db.flush()
        audit(db, "setup", user.id)
        tokens = _issue_tokens(db, user, new_id(), user_agent)
        db.commit()
    except IntegrityError:
        db.rollback()
        raise AuthError("Setup already completed", 403)
    except OperationalError:
        db.rollback()
        raise AuthError("Server busy, please retry", 503)
    return tokens


def login(db: Session, username: str, password: str, user_agent: str | None) -> dict:
    s = get_settings()
    now = utcnow()
    user = db.scalar(select(User).where(User.username == username.lower()))

    if user is None:
        security.verify_password(_dummy_hash(), password)
        audit(db, "login_failed", None, "unknown user")
        db.commit()
        raise AuthError("Invalid credentials")

    if user.locked_until and user.locked_until > now:
        audit(db, "login_blocked_locked", user.id)
        db.commit()
        raise AuthError("Account temporarily locked. Try again later.", 429)

    if not user.is_active or not security.verify_password(user.password_hash, password):
        user.failed_logins += 1
        if user.failed_logins >= s.max_failed_logins:
            user.locked_until = now + timedelta(minutes=s.lockout_minutes)
            user.failed_logins = 0
            audit(db, "account_locked", user.id)
        audit(db, "login_failed", user.id)
        db.commit()
        raise AuthError("Invalid credentials")

    user.failed_logins = 0
    user.locked_until = None
    tokens = _issue_tokens(db, user, new_id(), user_agent)
    audit(db, "login_ok", user.id)
    db.commit()
    return tokens


def _revoke_family(db: Session, family_id: str) -> None:
    db.execute(
        update(AuthSession)
        .where(AuthSession.family_id == family_id, AuthSession.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )


def _claim_session(db: Session, session_id: str) -> bool:
    """Atomically mark a refresh token as used. Exactly one concurrent caller can win."""
    result = db.execute(
        update(AuthSession)
        .where(AuthSession.id == session_id, AuthSession.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )
    return result.rowcount == 1


def _reject_reuse(db: Session, row: AuthSession) -> None:
    # A used token was presented again (replay or a lost race): kill the whole chain.
    _revoke_family(db, row.family_id)
    audit(db, "refresh_reuse_detected", row.user_id)
    db.commit()
    raise AuthError("Invalid refresh token")


def refresh(db: Session, refresh_token: str, user_agent: str | None) -> dict:
    row = db.scalar(
        select(AuthSession).where(AuthSession.token_hash == security.hash_token(refresh_token))
    )
    if row is None:
        raise AuthError("Invalid refresh token")

    if row.revoked_at is not None:
        _reject_reuse(db, row)

    if row.expires_at <= utcnow():
        raise AuthError("Refresh token expired")

    user = db.get(User, row.user_id)
    if user is None or not user.is_active:
        raise AuthError("Invalid refresh token")

    try:
        if not _claim_session(db, row.id):
            db.rollback()
            _reject_reuse(db, row)
        tokens = _issue_tokens(db, user, row.family_id, user_agent)
        audit(db, "token_refreshed", user.id)
        db.commit()
    except OperationalError:
        db.rollback()
        raise AuthError("Server busy, please retry", 503)
    return tokens


def logout(db: Session, user: User, family_id: str) -> None:
    _revoke_family(db, family_id)
    audit(db, "logout", user.id)
    db.commit()


def authenticate_access_token(db: Session, token: str) -> tuple[User, str]:
    try:
        claims = security.decode_access_token(token)
    except jwt.PyJWTError:
        raise AuthError("Invalid or expired token")

    family_id = claims["fam"]
    live = db.scalar(
        select(AuthSession.id).where(
            AuthSession.family_id == family_id,
            AuthSession.revoked_at.is_(None),
            AuthSession.expires_at > utcnow(),
        ).limit(1)
    )
    if live is None:
        raise AuthError("Session is no longer valid")

    user = db.get(User, claims["sub"])
    if user is None or not user.is_active:
        raise AuthError("Invalid or expired token")
    return user, family_id
