"""SQLAlchemy model for the profile_insights table."""

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.sql import func

from backend.services.db import Base


class ProfileInsight(Base):
    """Stores an extracted medical insight (disease, finding, or medication) for a user."""

    __tablename__ = "profile_insights"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    category = Column(String(20), nullable=False)
    value = Column(Text, nullable=False)
    detail = Column(Text, nullable=True)
    source = Column(String(20), nullable=True)
    confidence = Column(String(10), nullable=True)
    created_at = Column(DateTime, server_default=func.now())
