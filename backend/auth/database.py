import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base


# ==========================================
# 1. DATABASE DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if os.getenv("VERCEL") == "1":

    DATA_DIR = os.path.join(
        "/tmp",
        "ai_knowledge_platform",
        "auth"
    )

else:

    DATA_DIR = os.path.join(
        BASE_DIR,
        "data",
        "auth"
    )

os.makedirs(DATA_DIR, exist_ok=True)


# ==========================================
# 2. DATABASE LOCATION
# ==========================================

DATABASE_URL = (
    f"sqlite:///{os.path.join(DATA_DIR, 'users.db')}"
)


# ==========================================
# 3. DATABASE ENGINE
# ==========================================

engine = create_engine(
    DATABASE_URL,
    connect_args={
        "check_same_thread": False
    }
)


# ==========================================
# 4. DATABASE SESSION
# ==========================================

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


# ==========================================
# 5. DATABASE BASE MODEL
# ==========================================

Base = declarative_base()


# ==========================================
# 6. DATABASE CONNECTION
# ==========================================

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()