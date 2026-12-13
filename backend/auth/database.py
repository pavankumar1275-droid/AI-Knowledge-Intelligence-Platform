
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
IS_VERCEL = os.getenv("VERCEL") == "1"


# ==========================================
# 2. DATABASE CONFIGURATION
# ==========================================

if DATABASE_URL:

    # Normalize PostgreSQL connection URL.

    if DATABASE_URL.startswith("postgres://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgres://",
            "postgresql://",
            1
        )

    if DATABASE_URL.startswith("postgresql://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_recycle=300
    )

elif IS_VERCEL:

    raise RuntimeError(
        "DATABASE_URL is missing from Vercel environment variables."
    )

else:

    # Local development database.

    BASE_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    DATA_DIR = os.path.join(
        BASE_DIR,
        "data",
        "auth"
    )

    os.makedirs(DATA_DIR, exist_ok=True)

    SQLITE_URL = (
        f"sqlite:///{os.path.join(DATA_DIR, 'users.db')}"
    )

    engine = create_engine(
        SQLITE_URL,
        connect_args={
            "check_same_thread": False
        }
    )


# ==========================================
# 3. DATABASE SESSION
# ==========================================

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


# ==========================================
# 4. DATABASE BASE MODEL
# ==========================================

Base = declarative_base()


# ==========================================
# 5. DATABASE CONNECTION
# ==========================================

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
