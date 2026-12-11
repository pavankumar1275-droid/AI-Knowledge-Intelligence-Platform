from sqlalchemy import Column, Integer, String, Boolean, DateTime
from sqlalchemy.sql import func

from backend.auth.database import Base


class User(Base):

    __tablename__ = "users"

    # Unique user ID
    id = Column(Integer, primary_key=True, index=True)

    # User's full name
    full_name = Column(String(100), nullable=False)

    # User's email address
    email = Column(String(255), unique=True, index=True, nullable=False)

    # Securely hashed password
    hashed_password = Column(String(255), nullable=False)

    # User role
    role = Column(String(20), default="user", nullable=False)

    # Account status
    is_active = Column(Boolean, default=True, nullable=False)

    # Account creation date
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )