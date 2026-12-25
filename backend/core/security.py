"""Password hashing, bearer-token sessions and signed image links (standard library only)."""
import datetime
import hashlib
import hmac
import logging
import secrets
import time
from functools import lru_cache
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.access import set_viewer
from backend.database.connection import SessionLocal, get_db
from backend.database.models import AppSecret, AuthSession, User

logger = logging.getLogger("chest_xray_backend")

_PBKDF2_ITERATIONS = 200_000
_HASH_PREFIX = "pbkdf2_sha256"
SESSION_LIFETIME = datetime.timedelta(hours=12)
MIN_PASSWORD_LENGTH = 8
MAX_FAILED_LOGINS = 5
LOGIN_BLOCK_SECONDS = 15 * 60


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


# (client address, email) -> times of recent wrong passwords. In memory: a restart clears it, each worker counts alone.
_failed_logins: dict[tuple[str, str], list[float]] = {}


def check_password(request: Request, user: Optional[User], email: str, password: str) -> bool:
    """verify_password() with a limit on guessing: 429 after MAX_FAILED_LOGINS wrong ones in LOGIN_BLOCK_SECONDS."""
    now = time.time()
    for key, times in list(_failed_logins.items()):
        if times[-1] <= now - LOGIN_BLOCK_SECONDS:
            del _failed_logins[key]
    key = (request.client.host if request.client else "", email.lower().strip())
    recent = [t for t in _failed_logins.get(key, []) if t > now - LOGIN_BLOCK_SECONDS]
    if len(recent) >= MAX_FAILED_LOGINS:
        wait = int(recent[0] + LOGIN_BLOCK_SECONDS - now) + 1
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Juda ko'p noto'g'ri urinish. 15 daqiqadan keyin qayta urinib ko'ring.",
            headers={"Retry-After": str(wait)},
        )
    if user and verify_password(password, user.password_hash):
        _failed_logins.pop(key, None)
        return True
    _failed_logins[key] = recent + [now]
    return False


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


def delete_other_sessions(db: Session, user: User, token: str) -> None:
    db.query(AuthSession).filter(AuthSession.user_id == user.id, AuthSession.token_hash != _token_hash(token)).delete()
    db.commit()


def bearer_token(
    authorization: Optional[str] = Header(None),
    x_avicenna_token: Optional[str] = Header(None),
) -> Optional[str]:
    """FastAPI dependency: the login token. The page sends it in both headers, as Colab's proxy drops Authorization."""
    if x_avicenna_token:
        return x_avicenna_token
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return None


def get_current_user(
    request: Request,
    token: Optional[str] = Depends(bearer_token),
    db: Session = Depends(get_db),
) -> User:
    """FastAPI dependency: the logged-in user, or 401. Their database session then holds only what they may see."""
    if token:
        session = db.query(AuthSession).filter(AuthSession.token_hash == _token_hash(token)).first()
        if session and session.expires_at > _utcnow():
            user = db.query(User).filter(User.id == session.user_id).first()
            if user:
                set_viewer(db, user)
                # Access log: who asked for what and when. IDs only, no names; not one line per CT slice.
                if "/slices/" not in request.url.path:
                    logger.info(f"access user={user.id} {request.method} {request.url.path!r}")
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
