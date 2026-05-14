from db.database import SessionLocal
from db.models import ConversationMessage


def save_message(
    session_id: str,
    role: str,
    content: str
):
    db = SessionLocal()

    try:
        msg = ConversationMessage(
            session_id=session_id,
            role=role,
            content=content
        )

        db.add(msg)
        db.commit()

    finally:
        db.close()


def load_history(
    session_id: str,
    limit: int = 6
):
    db = SessionLocal()

    try:
        msgs = (
            db.query(ConversationMessage)
            .filter(
                ConversationMessage.session_id == session_id
            )
            .order_by(
                ConversationMessage.id.desc()
            )
            .limit(limit)
            .all()
        )

        msgs.reverse()

        history_text = ""

        for m in msgs:

            if m.role == "user":
                history_text += f"用户: {m.content}\n"

            else:
                history_text += f"助手: {m.content}\n"

        return history_text

    finally:
        db.close()