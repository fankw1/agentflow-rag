from db.database import SessionLocal
from db.models import UserMemory


def save_user_memory(
    content: str,
    user_id: str = "default",
    memory_type: str = "preference",
    importance: int = 1
):
    db = SessionLocal()

    try:
        memory = UserMemory(
            user_id=user_id,
            memory_type=memory_type,
            content=content,
            importance=importance,
            status="active"
        )

        db.add(memory)
        db.commit()
        db.refresh(memory)

        return memory

    finally:
        db.close()


def load_user_memories(
    user_id: str = "default",
    limit: int = 10
):
    db = SessionLocal()

    try:
        memories = (
            db.query(UserMemory)
            .filter(UserMemory.user_id == user_id)
            .filter(UserMemory.status == "active")
            .order_by(UserMemory.importance.desc(), UserMemory.id.desc())
            .limit(limit)
            .all()
        )

        if not memories:
            return ""

        text = ""

        for memory in memories:
            text += f"- {memory.content}\n"

        return text

    finally:
        db.close()