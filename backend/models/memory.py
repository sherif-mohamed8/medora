"""SQLAlchemy model for the medical_memory table."""

from sqlalchemy import Column, DateTime, ForeignKey, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from backend.services.db import Base


class MedicalMemory(Base):
    """Stores summarized medical memory entries per user over time."""

    __tablename__ = "medical_memory"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    summary = Column(Text, nullable=True)
    conditions = Column(JSONB, server_default="[]")
    findings = Column(JSONB, server_default="[]")
    timestamp = Column(DateTime, server_default=func.now())
