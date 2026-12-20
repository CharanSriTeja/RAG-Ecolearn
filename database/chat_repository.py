
# database/chat_repository.py

import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, desc, update, text

from database.connection import SessionLocal, engine
from database.models import Conversation, Message

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    BaseMessage
)


# --------------------------------------------------
# Helper: Convert ID into UUID
# --------------------------------------------------

_cursor_column_checked = False


def ensure_summary_cursor_column():
    """Idempotently ensure summarized_message_count exists on conversations table."""
    global _cursor_column_checked
    if _cursor_column_checked:
        return
    with engine.begin() as conn:
        conn.execute(
            text(
                "ALTER TABLE conversations "
                "ADD COLUMN IF NOT EXISTS summarized_message_count INTEGER NOT NULL DEFAULT 0"
            )
        )
    _cursor_column_checked = True


def to_uuid(value):
    if isinstance(value, uuid.UUID):
        return value

    return uuid.UUID(str(value))


def _derive_title_from_text(text: str, max_len: int = 60) -> str:
    first_line = next((line.strip() for line in (text or "").splitlines() if line.strip()), "")
    collapsed = re.sub(r"\s+", " ", first_line).strip()
    if not collapsed:
        return "New Conversation"
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


# --------------------------------------------------
# 1. Create a new conversation
# --------------------------------------------------

def create_conversation(user_id: str, title: str = "New Conversation"):
    ensure_summary_cursor_column()
    clean_title = (title or "").strip() or "New Conversation"

    with SessionLocal() as db:

        conversation = Conversation(
            user_id=str(user_id),
            title=clean_title[:255]
        )

        db.add(conversation)
        db.commit()
        db.refresh(conversation)

        return {
            "id": str(conversation.id),
            "user_id": conversation.user_id,
            "title": conversation.title,
            "summary": conversation.summary,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
        }


# --------------------------------------------------
# 2. Save a human or AI message
# --------------------------------------------------

def save_message(
    conversation_id: str,
    user_id: str,
    message: BaseMessage,
    sources: Optional[list] = None
):
    ensure_summary_cursor_column()

    if isinstance(message, HumanMessage):
        role = "human"

    elif isinstance(message, AIMessage):
        role = "ai"

    else:
        raise ValueError("Only HumanMessage and AIMessage are supported")

    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        # Verify conversation ownership
        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        new_message = Message(
            conversation_id=conversation_uuid,
            role=role,
            content=message.content,
            sources=sources or []
        )

        db.add(new_message)

        # Update last activity and auto-title untitled conversations on first user turn
        conversation.updated_at = datetime.now(timezone.utc)
        if role == "human" and conversation.title == "New Conversation":
            conversation.title = _derive_title_from_text(message.content)

        db.add(conversation)
        db.commit()
        db.refresh(new_message)

        return {
            "id": str(new_message.id),
            "conversation_id": str(new_message.conversation_id),
            "role": new_message.role,
            "content": new_message.content,
            "sources": new_message.sources,
            "created_at": new_message.created_at
        }


# --------------------------------------------------
# 3. Load complete conversation history
# --------------------------------------------------

def get_conversation_history(
    conversation_id: str,
    user_id: str
):

    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        messages = db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_uuid)
            .order_by(Message.created_at, Message.id)
        ).scalars().all()

        history = []

        for msg in messages:

            if msg.role == "human":
                history.append(
                    HumanMessage(content=msg.content)
                )

            elif msg.role == "ai":
                history.append(
                    AIMessage(content=msg.content)
                )

        return history


# --------------------------------------------------
# 4. Load recent messages
# --------------------------------------------------

def get_recent_messages(
    conversation_id: str,
    user_id: str,
    limit: int = 6
):

    if limit <= 0:
        raise ValueError("limit must be greater than zero")

    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        messages = db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_uuid)
            .order_by(desc(Message.created_at), desc(Message.id))
            .limit(limit)
        ).scalars().all()

        # Reverse to restore chronological order
        messages.reverse()

        history = []

        for msg in messages:

            if msg.role == "human":
                history.append(
                    HumanMessage(content=msg.content)
                )

            elif msg.role == "ai":
                history.append(
                    AIMessage(content=msg.content)
                )

        return history


# --------------------------------------------------
# 5. Get conversation summary
# --------------------------------------------------

def get_conversation_summary(
    conversation_id: str,
    user_id: str
):
    ensure_summary_cursor_column()
    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        return conversation.summary or ""


def get_conversation_context_state(
    conversation_id: str,
    user_id: str
):
    """Load persisted summary, cursor offset, and unsummarized Human/AI messages."""
    ensure_summary_cursor_column()
    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        offset = max(0, int(getattr(conversation, "summarized_message_count", 0) or 0))

        messages = db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_uuid)
            .order_by(Message.created_at, Message.id)
            .offset(offset)
        ).scalars().all()

        history = []
        for msg in messages:
            if msg.role == "human":
                history.append(HumanMessage(content=msg.content))
            elif msg.role == "ai":
                history.append(AIMessage(content=msg.content))

        return {
            "summary": conversation.summary or "",
            "summarized_count": offset,
            "messages": history,
        }


# --------------------------------------------------
# 6. Update conversation summary
# --------------------------------------------------

def update_conversation_summary(
    conversation_id: str,
    user_id: str,
    summary: str,
    summarized_count: Optional[int] = None,
):
    ensure_summary_cursor_column()
    conversation_uuid = to_uuid(conversation_id)

    values = {"summary": summary}
    if summarized_count is not None:
        values["summarized_message_count"] = max(0, int(summarized_count))

    with SessionLocal() as db:

        result = db.execute(
            update(Conversation)
            .where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
            .values(**values)
        )

        if result.rowcount == 0:
            raise ValueError("Conversation not found")

        db.commit()

        return True


# --------------------------------------------------
# 7. Get single conversation & message rows for API
# --------------------------------------------------

def get_conversation(conversation_id: str, user_id: str):
    ensure_summary_cursor_column()
    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        return {
            "id": str(conversation.id),
            "user_id": conversation.user_id,
            "title": conversation.title,
            "summary": conversation.summary,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
        }


def get_conversation_messages(conversation_id: str, user_id: str):
    ensure_summary_cursor_column()
    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        messages = db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_uuid)
            .order_by(Message.created_at, Message.id)
        ).scalars().all()

        return [
            {
                "id": str(msg.id),
                "conversation_id": str(msg.conversation_id),
                "role": msg.role,
                "content": msg.content,
                "sources": msg.sources or [],
                "created_at": msg.created_at,
            }
            for msg in messages
        ]


# --------------------------------------------------
# 8. Get all conversations for a user
# --------------------------------------------------

def get_user_conversations(user_id: str):
    ensure_summary_cursor_column()
    with SessionLocal() as db:

        conversations = db.execute(
            select(Conversation)
            .where(Conversation.user_id == str(user_id))
            .order_by(desc(Conversation.updated_at), desc(Conversation.created_at))
        ).scalars().all()

        return [
            {
                "id": str(c.id),
                "user_id": c.user_id,
                "title": c.title,
                "summary": c.summary,
                "created_at": c.created_at,
                "updated_at": c.updated_at
            }
            for c in conversations
        ]


# --------------------------------------------------
# 9. Delete a conversation
# --------------------------------------------------

def delete_conversation(
    conversation_id: str,
    user_id: str
):

    conversation_uuid = to_uuid(conversation_id)

    with SessionLocal() as db:

        conversation = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_uuid,
                Conversation.user_id == str(user_id)
            )
        ).scalar_one_or_none()

        if conversation is None:
            raise ValueError("Conversation not found")

        db.delete(conversation)
        db.commit()

        return True
