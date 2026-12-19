"""Password hashing, bearer-token sessions and signed image links (standard library only)."""
import datetime
import hashlib
import hmac
import secrets
import time
from functools import lru_cache
from typing import Optional

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.connection import SessionLocal, get_db
from backend.database.models import AppSecret, AuthSession, User

_PBKDF2_ITERATIONS = 200_000
_HASH_PREFIX = "pbkdf2_sha256"
SESSION_LIFETIME = datetime.timedelta(hours=12)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ITERATIONS)
    return f"{_HASH_PREFIX}${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def is_hashed(stored: str) -> bool:
    return (stored or "").startswith(_HASH_PREFIX + "$")


def verify_password(password: str, stored: str) -> bool:
    """Check a password. Accepts legacy plain-text values so old databases keep working until re-hashed."""
    if not stored:
        return False
    if not is_hashed(stored):
        return hmac.compare_digest(password.encode(), stored.encode())
    _, iterations, salt_hex, digest_hex = stored.split("$")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations))
    return hmac.compare_digest(digest.hex(), digest_hex)


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(db: Session, user: User) -> str:
    """Create a login session and return the bearer token (shown to the client once)."""
    token = secrets.token_urlsafe(32)
    db.add(AuthSession(token_hash=_token_hash(token), user_id=user.id, expires_at=_utcnow() + SESSION_LIFETIME))
    db.commit()
    return token


def delete_session(db: Session, token: str) -> None:
    db.query(AuthSession).filter(AuthSession.token_hash == _token_hash(token)).delete()
    db.commit()


def bearer_token(authorization: Optional[str]) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return None


def get_current_user(
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
) -> User:
    """FastAPI dependency: the logged-in user, or 401."""
    token = bearer_token(authorization)
    if token:
        session = db.query(AuthSession).filter(AuthSession.token_hash == _token_hash(token)).first()
        if session and session.expires_at > _utcnow():
            user = db.query(User).filter(User.id == session.user_id).first()
            if user:
                return user
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Tizimga kirish talab etiladi.",
        headers={"WWW-Authenticate": "Bearer"},
    )


# ---------- Links to stored images ----------

@lru_cache
def _image_key() -> bytes:
    """Random signing key, kept in the database so links survive a restart and work in every worker."""
    with SessionLocal() as db:
        row = db.get(AppSecret, "image_links")
        if row is None:
            try:
                db.add(AppSecret(name="image_links", value=secrets.token_hex(32)))
                db.commit()
            except IntegrityError:  # another worker created it first
                db.rollback()
            row = db.get(AppSecret, "image_links")
        return bytes.fromhex(row.value)


def _image_signature(expires: int, filename: str) -> str:
    return hmac.new(_image_key(), f"{expires}/{filename}".encode(), hashlib.sha256).hexdigest()


def sign_image_url(url: Optional[str]) -> Optional[str]:
    """/uploads/x.png as stored -> /uploads/<expiry>.<signature>/x.png for the browser. Other URLs are unchanged."""
    if not url or not url.startswith("/uploads/"):
        return url
    filename = url[len("/uploads/"):]
    # Whole hours, so the link (and the browser's cached copy) stays the same between requests
    expires = (int(time.time()) // 3600 + 1) * 3600 + int(SESSION_LIFETIME.total_seconds())
    return f"/uploads/{expires}.{_image_signature(expires, filename)}/{filename}"


def image_link_is_valid(signature: str, filename: str) -> bool:
    expires, _, digest = signature.partition(".")
    if not (expires.isascii() and expires.isdigit() and digest.isascii()) or len(expires) > 12:
        return False
    return int(expires) > time.time() and hmac.compare_digest(digest, _image_signature(int(expires), filename))
