"""SQLAlchemy model for the users table."""

from sqlalchemy import Column, DateTime, Integer, String
from sqlalchemy.sql import func

from backend.services.db import Base


class User(Base):
    """Represents a user of the Medical AI Assistant."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    age = Column(Integer, nullable=True)
    gender = Column(String(20), nullable=True)
    blood_type = Column(String(5), nullable=True)
    created_at = Column(DateTime, server_default=func.now())
    last_seen = Column(DateTime, server_default=func.now(), onupdate=func.now())
