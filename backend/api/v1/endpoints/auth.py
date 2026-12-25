import os
import uuid
import datetime
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from pydantic import BaseModel

from backend.core.security import (
    MIN_PASSWORD_LENGTH, bearer_token, check_password, create_session, delete_other_sessions, delete_session,
    get_current_user, hash_password, is_hashed
)
from backend.database.connection import get_db
from backend.database.models import User
from backend.init_db import DEFAULT_ADMIN_PASSWORD
from backend.repositories.user_repository import UserRepository
from backend.services.mappers import mask_card, user_to_dict

router = APIRouter()


class RegisterRequest(BaseModel):
    email: str
    username: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str


class SubscribeRequest(BaseModel):
    plan_type: str  # 'saas' | 'token' | 'university'
    card_number: Optional[str] = None


@router.post("/api/auth/register")
async def register_user(
    req: RegisterRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Create a doctor account. Only an Admin can do this (accounts are issued by the clinic administrator)."""
    if current_user.role != "Admin":
        raise HTTPException(status_code=403, detail="Faqat administrator yangi foydalanuvchi yarata oladi.")

    if "@" not in req.email or not req.username.strip() or not req.password:
        raise HTTPException(status_code=400, detail="To'g'ri email, ism va parol kiriting.")

    existing = UserRepository.get_by_email(db, req.email)
    if existing:
        raise HTTPException(status_code=400, detail="Ushbu email bilan foydalanuvchi allaqachon mavjud.")

    user_id = f"USR-{uuid.uuid4().hex[:6].upper()}"
    new_user = User(
        id=user_id,
        email=req.email.lower().strip(),
        username=req.username.strip(),
        password_hash=hash_password(req.password),
        role="Doctor",
        is_subscribed=1,          # Unlimited access by default
        plan_name="SaaS Obunasi (Cheksiz)",
        scan_tokens=99999,
        card_number=None,
        created_at=datetime.datetime.now().strftime("%Y-%m-%d")
    )
    UserRepository.add(db, new_user)
    db.commit()
    db.refresh(new_user)
    return user_to_dict(new_user)


@router.post("/api/auth/login")
async def login_user(req: LoginRequest, request: Request, db: Session = Depends(get_db)):
    user = UserRepository.get_by_email(db, req.email)
    if not check_password(request, user, req.email, req.password):
        raise HTTPException(status_code=401, detail="Email yoki parol noto'g'ri.")
    if not is_hashed(user.password_hash):
        # Upgrade a legacy plain-text password now that we know it is correct
        user.password_hash = hash_password(req.password)
        db.commit()
    token = create_session(db, user)
    # The default password is printed in the README, so the page asks the administrator to change it. Not in the Colab
    # demo (notebooks/colab_app.ipynb): its page opens only in the browser of the person who runs the notebook.
    private_demo = os.environ.get("AVICENNA_PRIVATE_DEMO") == "1"
    return {**user_to_dict(user), "token": token,
            "default_password": req.password == DEFAULT_ADMIN_PASSWORD and not private_demo}


@router.post("/api/auth/password")
async def change_password(
    req: PasswordChangeRequest,
    request: Request,
    token: Optional[str] = Depends(bearer_token),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Change your own password. Other devices are logged out."""
    if len(req.new_password.strip()) < MIN_PASSWORD_LENGTH:
        raise HTTPException(status_code=400, detail=f"Yangi parol kamida {MIN_PASSWORD_LENGTH} ta belgidan iborat bo'lsin.")
    if req.new_password == req.current_password:
        raise HTTPException(status_code=400, detail="Yangi parol eskisidan farq qilsin.")
    if not check_password(request, user, user.email, req.current_password):
        raise HTTPException(status_code=400, detail="Joriy parol noto'g'ri.")
    user.password_hash = hash_password(req.new_password)
    db.commit()
    delete_other_sessions(db, user, token)
    return {"status": "ok"}


@router.post("/api/auth/logout")
async def logout_user(token: Optional[str] = Depends(bearer_token), db: Session = Depends(get_db)):
    if token:
        delete_session(db, token)
    return {"status": "ok"}


@router.post("/api/auth/subscribe")
async def subscribe_user(
    req: SubscribeRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if req.plan_type == 'saas':
        user.is_subscribed = 1
        user.plan_name = "SaaS Obunasi (Eng ommabop)"
        user.scan_tokens = 99999
    elif req.plan_type == 'token':
        user.is_subscribed = 1
        user.plan_name = "Token-based to'lov"
        user.scan_tokens += 100
    elif req.plan_type == 'university':
        user.is_subscribed = 1
        user.plan_name = "Universitet / Tadqiqot Litsenziyasi"
        user.scan_tokens += 500
    else:
        raise HTTPException(status_code=400, detail="Noma'lum tarif.")

    if req.card_number:
        user.card_number = mask_card(req.card_number)  # no payment is taken here; the full number is never kept
    db.commit()
    db.refresh(user)
    return user_to_dict(user)


@router.get("/api/auth/me")
async def get_current_user_profile(user: User = Depends(get_current_user)):
    return user_to_dict(user)
