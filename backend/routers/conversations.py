from __future__ import annotations

from fastapi import APIRouter, Depends, Path, Query, Response

from app.core.errors import NotFoundError
from app.services.container import Container
from backend.dependencies import get_container, require_auth
from backend.schemas.common import UUID_PATTERN
from backend.schemas.conversations import (
    ConversationCreate, ConversationDetail, ConversationList, ConversationOut, MessageOut,
)

router = APIRouter(prefix="/conversations", tags=["conversations"], dependencies=[Depends(require_auth)])
ConversationId = Path(pattern=UUID_PATTERN, description="Conversation id (UUID)")


def _summary(item) -> ConversationOut:
    return ConversationOut(id=item.id, title=item.title, updated_at=item.updated_at, message_count=item.message_count)


@router.post("", status_code=201, response_model=ConversationOut, summary="Create an empty conversation")
def create_conversation(
    body: ConversationCreate | None = None, container: Container = Depends(get_container)
) -> ConversationOut:
    conversation_id = container.conversations.create(body.title if body else None)
    return _summary(container.conversations.get(conversation_id))


@router.get("", response_model=ConversationList, summary="Recent conversations, newest first")
def list_conversations(
    limit: int = Query(100, ge=1, le=200), container: Container = Depends(get_container)
) -> ConversationList:
    items = [_summary(c) for c in container.conversations.list(limit)]
    return ConversationList(items=items, total=len(items))


@router.get("/{conversation_id}", response_model=ConversationDetail, summary="A conversation with its messages")
def get_conversation(
    conversation_id: str = ConversationId, container: Container = Depends(get_container)
) -> ConversationDetail:
    summary = container.conversations.get(conversation_id.lower())
    if summary is None:
        raise NotFoundError("Unknown conversation", user_message="This conversation could not be found.")
    messages = [
        MessageOut(role=m.role, content=m.content, sources=m.sources)
        for m in container.conversations.messages(summary.id)
    ]
    return ConversationDetail(**_summary(summary).model_dump(), messages=messages)


@router.delete("/{conversation_id}", status_code=204, summary="Delete a conversation and its messages")
def delete_conversation(
    conversation_id: str = ConversationId, container: Container = Depends(get_container)
) -> Response:
    if not container.conversations.exists(conversation_id.lower()):
        raise NotFoundError("Unknown conversation", user_message="This conversation could not be found.")
    container.conversations.delete(conversation_id.lower())
    return Response(status_code=204)
