"""Chat endpoints. The turn logic mirrors what the Streamlit page did in-process: store the user
message, retrieve, stream the answer through the output sanitiser, validate citations, store the answer."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.errors import AppError, NotFoundError
from app.core.sanitize import sanitize_stream
from app.llm.base import ChatMessage
from app.models.schemas import RagAnswer, RetrievalOutcome
from app.services.container import Container
from backend.dependencies import get_container, rate_limited, require_auth
from backend.errors import classify
from backend.schemas.chat import AssistantMessage, ChatRequest, ChatResponse, SourceOut

log = logging.getLogger(__name__)
router = APIRouter(
    prefix="/chat", tags=["chat"], dependencies=[Depends(require_auth), Depends(rate_limited("chat"))]
)


def _begin(container: Container, body: ChatRequest) -> tuple[str, list[ChatMessage], RetrievalOutcome]:
    conversations = container.conversations
    if body.conversation_id:
        if not conversations.exists(body.conversation_id):
            raise NotFoundError("Unknown conversation", user_message="This conversation could not be found.")
        conversation_id = body.conversation_id
    else:
        conversation_id = conversations.create(body.message)
    history = conversations.history(conversation_id)
    conversations.add_message(conversation_id, "user", body.message)
    outcome = container.rag.retrieve(
        body.message, history, document_ids=body.document_ids, top_k=body.top_k, threshold=body.threshold
    )
    return conversation_id, history, outcome


def _finish(container: Container, conversation_id: str, text: str, outcome: RetrievalOutcome) -> RagAnswer:
    result = container.rag.finalize(text, outcome)
    if result.invalid_citations:
        log.warning("Removed citation numbers with no matching source: %s", result.invalid_citations)
    container.conversations.add_message(
        conversation_id, "assistant", result.text, [s.to_dict() for s in result.sources]
    )
    return result


def _response(conversation_id: str, result: RagAnswer) -> ChatResponse:
    return ChatResponse(
        conversation_id=conversation_id,
        message=AssistantMessage(content=result.text, sources=[SourceOut(**s.to_dict()) for s in result.sources]),
        standalone_query=result.standalone_query,
        invalid_citations=result.invalid_citations,
    )


def _sse(event: str, data: dict) -> str:
    # ensure_ascii escapes U+2028 and friends, which some line splitters treat as line breaks.
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"


@router.post("", response_model=ChatResponse, summary="Ask a question (complete answer in one response)")
def chat(body: ChatRequest, container: Container = Depends(get_container)) -> ChatResponse:
    conversation_id, history, outcome = _begin(container, body)
    text = "".join(sanitize_stream(container.rag.stream_answer(body.message, history, outcome)))
    return _response(conversation_id, _finish(container, conversation_id, text, outcome))


@router.post(
    "/stream", summary="Ask a question and stream the answer as Server-Sent Events",
    responses={200: {"content": {"text/event-stream": {}}, "description": (
        "Events: `meta` {conversation_id, standalone_query}; `token` {text}; "
        "`done` {conversation_id, message{content, sources}, invalid_citations}; "
        "`error` {code, message}. `done.message.content` is the authoritative final text."
    )}},
)
def chat_stream(body: ChatRequest, container: Container = Depends(get_container)) -> StreamingResponse:
    # Everything that can fail with a proper HTTP status (unknown conversation, retrieval/config
    # errors) happens before the first byte is sent. Failures while generating arrive as `error` events.
    conversation_id, history, outcome = _begin(container, body)

    def events() -> Iterator[str]:
        yield _sse("meta", {"conversation_id": conversation_id, "standalone_query": outcome.standalone_query})
        parts: list[str] = []
        try:
            for token in sanitize_stream(container.rag.stream_answer(body.message, history, outcome)):
                parts.append(token)
                yield _sse("token", {"text": token})
            result = _finish(container, conversation_id, "".join(parts), outcome)
            yield _sse("done", _response(conversation_id, result).model_dump())
        except AppError as exc:
            _, code = classify(exc)
            yield _sse("error", {"code": code, "message": exc.user_message})
        except Exception:
            log.exception("Unexpected failure while streaming an answer")
            yield _sse("error", {"code": "internal_error", "message": "The response could not be generated."})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
