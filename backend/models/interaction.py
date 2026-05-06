"""SQLAlchemy model for the interactions table."""

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.sql import func

from backend.services.db import Base


class Interaction(Base):
    """Stores a single chat interaction between a user and an agent."""

    __tablename__ = "interactions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    message_snippet = Column(Text, nullable=True)
    agent_used = Column(String(200), nullable=True)
    response_snippet = Column(Text, nullable=True)
    timestamp = Column(DateTime, server_default=func.now())
