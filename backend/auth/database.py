
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

DATABASE_URL = os.getenv("DATABASE_URL")

# Use PostgreSQL on Vercel.
# Use SQLite locally if DATABASE_URL is not configured.

if DATABASE_URL:

    # SQLAlchemy expects postgresql://
    # Normalize Neon connection strings if needed.
    DATABASE_URL = DATABASE_URL.replace(
        "postgres://",
        "postgresql://",
        1
    )

    DATABASE_URL = DATABASE_URL.replace(
        "postgresql://",
        "postgresql+psycopg://",
        1
    ) if DATABASE_URL.startswith("postgresql://") else DATABASE_URL

    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_recycle=300,
    )

else:

    BASE_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    DATA_DIR = os.path.join(
        BASE_DIR,
        "data",
        "auth"
    )

    os.makedirs(DATA_DIR, exist_ok=True)

    SQLITE_URL = f"sqlite:///{os.path.join(DATA_DIR, 'users.db')}"

    engine = create_engine(
        SQLITE_URL,
        connect_args={
            "check_same_thread": False
        }
    )


# ==========================================
# 2. DATABASE SESSION
# ==========================================

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


# ==========================================
# 3. DATABASE BASE MODEL
# ==========================================

Base = declarative_base()


# ==========================================
# 4. DATABASE CONNECTION
# ==========================================

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()