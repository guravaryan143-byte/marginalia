from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select

from app.core.errors import NotFoundError
from app.database.engine import session_scope
from app.llm.base import ChatMessage
from app.models.tables import Conversation, Message, utcnow

_TITLE_LENGTH = 60


@dataclass(frozen=True)
class ConversationSummary:
    id: str
    title: str
    updated_at: datetime
    message_count: int


@dataclass(frozen=True)
class StoredMessage:
    role: str
    content: str
    sources: list[dict]


class ConversationService:
    def __init__(self, session_factory):
        self._sf = session_factory
        # ``seq`` is max+1; serialise writers in this process so two threads cannot pick the same number.
        self._write_lock = threading.Lock()

    def create(self, first_message: str | None = None) -> str:
        title = " ".join((first_message or "").split())[:_TITLE_LENGTH] or "New chat"
        with session_scope(self._sf) as session:
            conversation = Conversation(title=title)
            session.add(conversation)
            session.flush()
            return conversation.id

    def add_message(
        self, conversation_id: str, role: str, content: str, sources: list[dict] | None = None
    ) -> None:
        with self._write_lock, session_scope(self._sf) as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                raise NotFoundError("Unknown conversation", user_message="This conversation no longer exists.")
            last = session.execute(
                select(func.max(Message.seq)).where(Message.conversation_id == conversation_id)
            ).scalar_one()
            session.add(
                Message(
                    conversation_id=conversation_id,
                    seq=(last or 0) + 1,
                    role=role,
                    content=content,
                    sources=sources or [],
                )
            )
            conversation.updated_at = utcnow()

    def messages(self, conversation_id: str) -> list[StoredMessage]:
        with session_scope(self._sf) as session:
            rows = session.execute(
                select(Message).where(Message.conversation_id == conversation_id).order_by(Message.seq)
            ).scalars()
            return [StoredMessage(m.role, m.content, list(m.sources or [])) for m in rows]

    def history(self, conversation_id: str) -> list[ChatMessage]:
        return [ChatMessage(m.role, m.content) for m in self.messages(conversation_id)]

    def list(self, limit: int = 100) -> list[ConversationSummary]:
        with session_scope(self._sf) as session:
            counts = (
                select(Message.conversation_id, func.count(Message.id).label("n"))
                .group_by(Message.conversation_id)
                .subquery()
            )
            rows = session.execute(
                select(Conversation, func.coalesce(counts.c.n, 0))
                .outerjoin(counts, counts.c.conversation_id == Conversation.id)
                .order_by(Conversation.updated_at.desc())
                .limit(limit)
            ).all()
            return [ConversationSummary(c.id, c.title, c.updated_at, int(n)) for c, n in rows]

    def get(self, conversation_id: str) -> ConversationSummary | None:
        with session_scope(self._sf) as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                return None
            count = session.execute(
                select(func.count(Message.id)).where(Message.conversation_id == conversation_id)
            ).scalar_one()
            return ConversationSummary(conversation.id, conversation.title, conversation.updated_at, int(count))

    def exists(self, conversation_id: str) -> bool:
        with session_scope(self._sf) as session:
            return session.get(Conversation, conversation_id) is not None

    def delete(self, conversation_id: str) -> None:
        with session_scope(self._sf) as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is not None:
                session.delete(conversation)
