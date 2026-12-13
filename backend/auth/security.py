import os
import jwt

from pwdlib import PasswordHash
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")

JWT_ALGORITHM = "HS256"

ACCESS_TOKEN_EXPIRE_MINUTES = 30


# ==========================================
# 2. PASSWORD HASHING CONFIGURATION
# ==========================================

password_hash = PasswordHash.recommended()


# ==========================================
# 3. HASH PASSWORD
# ==========================================

def hash_password(password: str) -> str:

    if not password:
        raise ValueError("Password cannot be empty.")

    return password_hash.hash(password)


# ==========================================
# 4. VERIFY PASSWORD
# ==========================================

def verify_password(
    plain_password: str,
    hashed_password: str
) -> bool:

    if not plain_password or not hashed_password:
        return False

    try:
        return password_hash.verify(
            plain_password,
            hashed_password
        )

    except Exception:
        return False


# ==========================================
# 5. CREATE JWT ACCESS TOKEN
# ==========================================

def create_access_token(user_id: int) -> str:

    if not JWT_SECRET_KEY:
        raise RuntimeError(
            "JWT_SECRET_KEY is missing from environment variables."
        )

    now = datetime.now(timezone.utc)

    expire = now + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": expire
    }

    return jwt.encode(
        payload,
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM
    )