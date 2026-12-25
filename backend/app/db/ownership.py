"""Ownership checks. Every lookup of a user-owned record by id must go through these helpers.

A record that exists but belongs to someone else is reported exactly like a missing one,
so ids cannot be probed. API layers map NotFoundError to HTTP 404.
"""
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Conversation, Memory, Message


class NotFoundError(Exception):
    pass


def get_owned_conversation(db: Session, conversation_id: str, user_id: str) -> Conversation:
    obj = db.get(Conversation, conversation_id)
    if obj is None or obj.user_id != user_id:
        raise NotFoundError("Not found")
    return obj


def get_owned_memory(db: Session, memory_id: str, user_id: str) -> Memory:
    obj = db.get(Memory, memory_id)
    if obj is None or obj.user_id != user_id:
        raise NotFoundError("Not found")
    return obj


def get_owned_message(db: Session, message_id: str, user_id: str) -> Message:
    obj = db.scalar(
        select(Message)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(Message.id == message_id, Conversation.user_id == user_id)
    )
    if obj is None:
        raise NotFoundError("Not found")
    return obj
