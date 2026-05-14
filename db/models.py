from datetime import datetime

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime,
    Float
)

from db.database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    filename = Column(
        String(255),
        nullable=False
    )

    source = Column(
        String(500),
        nullable=False
    )

    file_type = Column(
        String(50)
    )

    chunks = Column(
        Integer,
        default=0
    )

    status = Column(
        String(50),
        default="active"
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    session_id = Column(
        String(100),
        unique=True,
        index=True
    )

    title = Column(
        String(255),
        default="新会话"
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    session_id = Column(
        String(100),
        index=True
    )

    role = Column(
        String(50)
    )

    content = Column(
        Text
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    question = Column(
        Text,
        nullable=False
    )

    decision = Column(
        String(50)
    )

    answer = Column(Text)

    latency_ms = Column(
        Float,
        nullable=True
    )

    source_count = Column(
        Integer,
        default=0
    )

    error_message = Column(
        Text,
        nullable=True
    )

    status = Column(
        String(50),
        default="success"
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )
from sqlalchemy import Column, Integer, Text, DateTime

class ConversationMessage(Base):
    __tablename__ = "conversation_messages"

    id = Column(Integer, primary_key=True, index=True)

    session_id = Column(Text, index=True)

    role = Column(Text)  # user / assistant

    content = Column(Text)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )
class UserMemory(Base):
    __tablename__ = "user_memories"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(String(100), index=True, default="default")

    memory_type = Column(String(50), default="preference")
    content = Column(Text, nullable=False)

    importance = Column(Integer, default=1)
    status = Column(String(50), default="active")

    created_at = Column(DateTime, default=datetime.utcnow)