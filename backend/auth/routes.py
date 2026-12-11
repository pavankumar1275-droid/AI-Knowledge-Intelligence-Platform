import os
import secrets
import jwt
import logging  # ADD THIS

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from backend.auth.database import get_db
from backend.auth.models import User
from backend.auth.security import (
    hash_password,
    verify_password,
    create_access_token,
    JWT_SECRET_KEY,
    JWT_ALGORITHM
)

# ADD THIS LINE HERE
logger = logging.getLogger(__name__)


# ==========================================
# ROUTER CONFIGURATION
# ==========================================

# ==========================================
# ROUTER CONFIGURATION
# ==========================================

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)
from sqlalchemy import text


@router.get("/debug-db")
def debug_database(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db.query(User).count()

        return {
            "status": "success",
            "database": "connected",
            "users_table": "available"
        }

    except Exception as error:
        logger.exception("DATABASE DIAGNOSTIC FAILED")

        return {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error)
        }
bearer_scheme = HTTPBearer()


# ==========================================
# GOOGLE CONFIGURATION
# ==========================================

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")


# ==========================================
# REQUEST MODELS
# ==========================================

class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class GoogleLoginRequest(BaseModel):
    credential: str = Field(min_length=1)


# ==========================================
# EMAIL NORMALIZATION
# ==========================================

def normalize_email(email: str) -> str:
    return email.strip().lower()


# ==========================================
# COMMON LOGIN RESPONSE
# ==========================================

def create_login_response(user: User):
    access_token = create_access_token(user.id)

    return {
        "message": "Login successful.",
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": 1800,
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": user.role
        }
    }


# ==========================================
# REGISTER USER
# ==========================================
@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED
)
def register_user(
    request: RegisterRequest,
    db: Session = Depends(get_db)
):

    try:
        email = normalize_email(str(request.email))

        existing_user = db.query(User).filter(
            User.email == email
        ).first()

        if existing_user:
            raise HTTPException(
                status_code=409,
                detail="Email already registered."
            )

        new_user = User(
            full_name=request.full_name.strip(),
            email=email,
            hashed_password=hash_password(request.password),
            role="user",
            is_active=True
        )

        db.add(new_user)
        db.commit()
        db.refresh(new_user)

        return {
            "message": "User registered successfully.",
            "user_id": new_user.id,
            "email": new_user.email
        }

    except HTTPException:
        raise

    except Exception:
        db.rollback()

        logger.exception(
            "USER REGISTRATION FAILED"
        )

        raise HTTPException(
            status_code=500,
            detail="Registration failed. Check server logs."
        )

# ==========================================
# EMAIL AND PASSWORD LOGIN
# ==========================================

@router.post("/login")
def login_user(
    request: LoginRequest,
    db: Session = Depends(get_db)
):

    email = normalize_email(str(request.email))

    user = db.query(User).filter(
        User.email == email
    ).first()

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )

    try:
        password_valid = verify_password(
            request.password,
            user.hashed_password
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Password verification failed."
        )

    if not password_valid:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Account is inactive."
        )

    return create_login_response(user)


# ==========================================
# GOOGLE SIGN-IN
# ==========================================

@router.post("/google")
def google_login(
    request: GoogleLoginRequest,
    db: Session = Depends(get_db)
):

    if not GOOGLE_CLIENT_ID:
        raise HTTPException(
            status_code=500,
            detail="Google Client ID is not configured."
        )

    # Verify Google's ID token.
    try:
        google_user = id_token.verify_oauth2_token(
            request.credential,
            google_requests.Request(),
            GOOGLE_CLIENT_ID
        )

    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Google authentication token."
        )

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Google authentication is temporarily unavailable."
        )

    # Require a verified Google email.
    email = google_user.get("email")

    if not email or google_user.get("email_verified") is not True:
        raise HTTPException(
            status_code=401,
            detail="Google account email is not verified."
        )

    email = normalize_email(email)

    # Find an existing account.
    user = db.query(User).filter(
        User.email == email
    ).first()

    # Create an account if it does not exist.
    if not user:

        full_name = (
            google_user.get("name")
            or google_user.get("given_name")
            or "Google User"
        )

        # Generate a random password for Google-only accounts.
        random_password = secrets.token_urlsafe(32)

        user = User(
            full_name=full_name[:100],
            email=email,
            hashed_password=hash_password(random_password),
            role="user",
            is_active=True
        )

        db.add(user)
        db.commit()
        db.refresh(user)

    # Check account status.
    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Account is inactive."
        )

    return create_login_response(user)


# ==========================================
# GET CURRENT USER
# ==========================================

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db)
):

    if not JWT_SECRET_KEY:
        raise HTTPException(
            status_code=500,
            detail="JWT configuration is missing."
        )

    token = credentials.credentials

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM]
        )

        user_id = payload.get("sub")

        if user_id is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token."
            )

        user_id = int(user_id)

    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token."
        )

    user = db.query(User).filter(
        User.id == user_id
    ).first()

    if not user or not user.is_active:
        raise HTTPException(
            status_code=401,
            detail="User not found or inactive."
        )

    return user


# ==========================================
# GET MY PROFILE
# ==========================================

@router.get("/me")
def get_my_profile(
    current_user: User = Depends(get_current_user)
):

    return {
        "id": current_user.id,
        "full_name": current_user.full_name,
        "email": current_user.email,
        "role": current_user.role,
        "is_active": current_user.is_active
    }


# ==========================================
# CHANGE PASSWORD
# ==========================================

@router.post("/change-password")
def change_password(
    request: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    if not verify_password(
        request.current_password,
        current_user.hashed_password
    ):
        raise HTTPException(
            status_code=400,
            detail="Current password is incorrect."
        )

    if verify_password(
        request.new_password,
        current_user.hashed_password
    ):
        raise HTTPException(
            status_code=400,
            detail="New password must be different."
        )

    current_user.hashed_password = hash_password(
        request.new_password
    )

    db.commit()

    return {
        "message": "Password changed successfully. Please log in again."
    }