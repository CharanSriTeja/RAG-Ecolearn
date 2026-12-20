import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import chromadb
from dotenv import load_dotenv
from fastapi import APIRouter, Body, Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Load EcoLearn-RAG/.env before importing database/generation/agent modules
load_dotenv(BASE_DIR / ".env")

import retrieve  # noqa: E402
from agent.graph import rag_graph  # noqa: E402
from agent.nodes import format_sources, set_hybrid_retriever  # noqa: E402
from database import chat_repository  # noqa: E402
from generation import (  # noqa: E402
    build_context,
    complete_rag_answer,
    generate_quiz_questions,
    rerank_chunks,
)


# --------------------------------------------------
# Schemas
# --------------------------------------------------

class HistoryMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: Optional[str] = None
    message: Optional[str] = None
    conversation_id: Optional[str] = None
    band: str = "achiever"
    history: list[HistoryMessage] = Field(default_factory=list)


class ConversationItem(BaseModel):
    id: str
    user_id: Optional[str] = None
    title: str
    summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    conversations: list[ConversationItem]


class CreateConversationRequest(BaseModel):
    title: Optional[str] = None


class MessageItem(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime


class MessagesResponse(BaseModel):
    conversation: ConversationItem
    messages: list[MessageItem]


class DeleteConversationResponse(BaseModel):
    deleted: bool
    id: str


class SourceItem(BaseModel):
    n: int
    source_id: str
    chunk_id: str
    breadcrumb: str
    page_label: str
    source: str
    chapter: str
    page_start: Any
    page_end: Any


class AskResponse(BaseModel):
    answer: str
    enough_context: bool
    sources: list[SourceItem]
    follow_ups: list[str]
    standalone_question: str
    band: str
    query_classification: dict[str, Any]
    retrieval_strategy: str
    conversation_id: Optional[str] = None
    conversation: Optional[ConversationItem] = None


class ChatResponse(BaseModel):
    reply: str
    enoughContext: bool
    sources: list[SourceItem]
    followUps: list[str]
    standalone_question: str
    band: str
    query_classification: dict[str, Any]
    retrieval_strategy: str
    conversation_id: Optional[str] = None
    conversation: Optional[ConversationItem] = None


class QuizGenerateRequest(BaseModel):
    band: str = "explorer"
    grade: Optional[int] = None
    topic: str = "mixed"
    count: int = 5
    exclude_questions: list[str] = Field(default_factory=list)


class QuizGenerateResponse(BaseModel):
    questions: list[dict[str, Any]]
    generated_count: int


# --------------------------------------------------
# Controller
# --------------------------------------------------

class RAGController:
    """Orchestrates query classification, strategy-based retrieval, and grounded generation."""

    def __init__(self, dense, bm25, hybrid, total_chunks: int):
        self.dense = dense
        self.bm25 = bm25
        self.hybrid = hybrid
        self.total_chunks = total_chunks

    @staticmethod
    def _resolve_question(payload: AskRequest) -> str:
        raw = payload.question if payload.question is not None else payload.message
        question = (raw or "").strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question is required.")
        return question

    @staticmethod
    def _build_planning_input(question: str, history: list[HistoryMessage], classification: dict) -> str:
        needs_context = (
            classification["features"].get("context_reference")
            or classification["query_type"] == "AMBIGUOUS"
        )
        if not needs_context or not history:
            return question

        recent_turns = "\n".join(
            f"{turn.role}: {turn.content.strip()}"
            for turn in history[-4:]
            if turn.content.strip()
        )
        if not recent_turns:
            return question
        return f"Recent conversation:\n{recent_turns}\n\nFollow-up question: {question}"

    def _select_retrieval(self, question: str, history: list[HistoryMessage]):
        classification = retrieve.classify_query(question)
        query_type = classification["query_type"]
        complexity = classification["complexity"]
        planning_input = self._build_planning_input(question, history, classification)

        plan = {"action": "original", "queries": [question], "clarification_needed": False}
        if classification["needs_llm"]:
            plan = retrieve.llm_query_planner(planning_input, classification)

        if plan.get("clarification_needed") and not history:
            clarification = (
                plan.get("clarification_question")
                or "Could you clarify which environmental topic or chapter you are asking about?"
            )
            return {
                "classification": classification,
                "strategy": "clarification",
                "search_queries": [],
                "standalone_question": question,
                "clarification": clarification,
                "retrieved_chunks": [],
            }

        search_queries = [q for q in plan.get("queries", []) if isinstance(q, str) and q.strip()]
        if not search_queries:
            search_queries = [question]
        standalone_question = search_queries[0]

        # Select retriever based on query classification
        if query_type in {"COMPARISON", "MULTI_PART", "MULTI_HOP"} or complexity == "HIGH":
            strategy = "hybrid_rrf_planned"
            retrieved_chunks = self.hybrid.search(search_queries)
        elif query_type == "FACTUAL":
            strategy = "hybrid_rrf"
            retrieved_chunks = self.hybrid.search(search_queries)
        else:
            # GENERAL / CONCEPTUAL low-to-medium complexity queries use fast dense retrieval,
            # falling back to hybrid RRF if dense coverage is sparse.
            strategy = "dense"
            retrieved_chunks = self.dense.search(standalone_question, retrieve.DENSE_TOP_K)
            if len(retrieved_chunks) < 2:
                strategy = "hybrid_rrf_fallback"
                retrieved_chunks = self.hybrid.search(search_queries)

        return {
            "classification": classification,
            "strategy": strategy,
            "search_queries": search_queries,
            "standalone_question": standalone_question,
            "clarification": None,
            "retrieved_chunks": retrieved_chunks,
        }

    @staticmethod
    def _format_sources(raw_sources: list[dict], retrieved_chunks: list[dict]) -> list[SourceItem]:
        return [
            SourceItem(**item)
            for item in format_sources(raw_sources, retrieved_chunks)
        ]

    def handle_ask(self, payload: AskRequest) -> AskResponse:
        question = self._resolve_question(payload)
        plan_result = self._select_retrieval(question, payload.history)

        if plan_result["clarification"]:
            return AskResponse(
                answer=plan_result["clarification"],
                enough_context=False,
                sources=[],
                follow_ups=[],
                standalone_question=plan_result["standalone_question"],
                band=payload.band,
                query_classification=plan_result["classification"],
                retrieval_strategy=plan_result["strategy"],
            )

        retrieved_chunks = plan_result["retrieved_chunks"]
        rag_result = complete_rag_answer(plan_result["standalone_question"], retrieved_chunks)
        answer_text = rag_result["answer"]
        sources = self._format_sources(rag_result["sources"], retrieved_chunks)
        enough_context = bool(sources) and "couldn't find relevant information" not in answer_text.lower()

        return AskResponse(
            answer=answer_text,
            enough_context=enough_context,
            sources=sources,
            follow_ups=[],
            standalone_question=plan_result["standalone_question"],
            band=payload.band,
            query_classification=plan_result["classification"],
            retrieval_strategy=plan_result["strategy"],
        )


# --------------------------------------------------
# Application & Lifespan
# --------------------------------------------------

def init_controller() -> RAGController:
    retrieve.INPUT_FILE = BASE_DIR / "processed" / "chunks.jsonl"
    retrieve.DB_PATH = str(BASE_DIR / "chroma_db")

    chunks = retrieve.load_chunks()
    model = SentenceTransformer(retrieve.MODEL_NAME, device="cpu")
    client = chromadb.PersistentClient(path=retrieve.DB_PATH)
    collection = client.get_collection(name=retrieve.COLLECTION_NAME)

    dense = retrieve.DenseRetriever(model, collection)
    bm25 = retrieve.BM25Retriever(chunks)
    hybrid = retrieve.HybridRetriever(dense, bm25)
    return RAGController(dense=dense, bm25=bm25, hybrid=hybrid, total_chunks=len(chunks))


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    controller = init_controller()
    app_instance.state.controller = controller
    set_hybrid_retriever(controller.hybrid)
    yield


def get_controller() -> RAGController:
    controller = getattr(app.state, "controller", None)
    if controller is None:
        raise HTTPException(status_code=503, detail="RAG controller is not initialized yet.")
    return controller


def verify_rag_api_key(x_rag_key: Optional[str] = Header(default=None)):
    expected_key = os.getenv("RAG_API_KEY")
    if expected_key and x_rag_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid RAG API key.")


def get_current_user_id(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
) -> str:
    user_id = (x_user_id or "").strip()
    if not user_id:
        raise HTTPException(status_code=401, detail="Authenticated user ID is required.")
    return user_id


def _handle_repo_error(exc: ValueError):
    msg = str(exc).lower()
    if "not found" in msg:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    raise HTTPException(status_code=400, detail="Invalid conversation ID.")


def _build_initial_rag_state(user_id: str, conversation_id: str, question: str) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "conversation_id": conversation_id,
        "question": question,
        "standalone_question": question,
        "chat_history": [],
        "conversation_summary": "",
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "context": "",
        "sources": [],
        "answer": "",
        "max_retrieval_attempts": 2,
        "max_verification_attempts": 1,
        "summarization_threshold": 10,
        "recent_messages_to_keep": 5,
        "summarization_retries": 1,
    }


def _extract_graph_outcome(final_state: dict[str, Any], question: str) -> dict[str, Any]:
    answer_text = final_state.get("answer") or "Sorry, I could not generate a response."
    standalone_q = final_state.get("rewritten_query") or final_state.get("standalone_question") or question
    sources = final_state.get("sources") or []
    response_type = final_state.get("response_type") or "grounded"

    if response_type == "direct":
        enough_context = True
    elif "evidence_sufficient" in final_state:
        enough_context = bool(final_state.get("evidence_sufficient"))
    else:
        enough_context = bool(sources) and "couldn't find relevant information" not in answer_text.lower()

    trace = final_state.get("trace") or {}
    return {
        "answer": answer_text,
        "standalone_question": standalone_q,
        "sources": sources,
        "enough_context": enough_context,
        "query_classification": {
            "pipeline": "agentic_langgraph_rag",
            "intent": final_state.get("intent", "ncert_query"),
            "query_type": final_state.get("query_type", "GENERAL"),
            "response_type": response_type,
            "trace": trace,
        },
        "retrieval_strategy": f"agentic_{response_type}",
    }


def _invoke_persistent_rag(question: str, band: str, user_id: str, conversation_id: Optional[str]) -> AskResponse:
    if conversation_id:
        try:
            chat_repository.get_conversation(conversation_id, user_id)
            active_conv_id = conversation_id
        except ValueError as exc:
            _handle_repo_error(exc)
    else:
        created = chat_repository.create_conversation(user_id=user_id)
        active_conv_id = created["id"]

    # Ensure rag_graph uses the warmed HybridRetriever if lifespan hasn't set it (e.g. custom callers)
    controller = getattr(app.state, "controller", None)
    if controller is not None:
        set_hybrid_retriever(controller.hybrid)

    graph_result = rag_graph.invoke(_build_initial_rag_state(user_id, active_conv_id, question))
    outcome = _extract_graph_outcome(graph_result, question)
    sources = [SourceItem(**src) for src in outcome["sources"]]
    updated_conv = chat_repository.get_conversation(active_conv_id, user_id)

    return AskResponse(
        answer=outcome["answer"],
        enough_context=outcome["enough_context"],
        sources=sources,
        follow_ups=[],
        standalone_question=outcome["standalone_question"],
        band=band,
        query_classification=outcome["query_classification"],
        retrieval_strategy=outcome["retrieval_strategy"],
        conversation_id=active_conv_id,
        conversation=ConversationItem(**updated_conv),
    )


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _prepare_persistent_stream(
    question: str,
    band: str,
    user_id: str,
    conversation_id: Optional[str],
):
    if conversation_id:
        try:
            conv = chat_repository.get_conversation(conversation_id, user_id)
            active_conv_id = conversation_id
        except ValueError as exc:
            _handle_repo_error(exc)
    else:
        conv = chat_repository.create_conversation(user_id=user_id)
        active_conv_id = conv["id"]

    controller = getattr(app.state, "controller", None)
    if controller is not None:
        set_hybrid_retriever(controller.hybrid)

    initial_state = _build_initial_rag_state(user_id, active_conv_id, question)

    def event_generator():
        yield _sse_event({
            "type": "meta",
            "conversation_id": active_conv_id,
            "conversation": conv,
        })

        final_state: dict[str, Any] = {}
        try:
            for mode, chunk in rag_graph.stream(
                initial_state,
                stream_mode=["custom", "values"],
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    yield _sse_event(chunk)
                elif mode == "values" and isinstance(chunk, dict):
                    final_state = chunk

            outcome = _extract_graph_outcome(final_state, question)
            updated_conv = chat_repository.get_conversation(active_conv_id, user_id)

            yield _sse_event({
                "type": "done",
                "reply": outcome["answer"],
                "answer": outcome["answer"],
                "enoughContext": outcome["enough_context"],
                "enough_context": outcome["enough_context"],
                "sources": outcome["sources"],
                "followUps": [],
                "standalone_question": outcome["standalone_question"],
                "band": band,
                "query_classification": outcome["query_classification"],
                "retrieval_strategy": outcome["retrieval_strategy"],
                "conversation_id": active_conv_id,
                "conversation": updated_conv,
            })
        except Exception as exc:
            yield _sse_event({
                "type": "error",
                "error": str(exc) or "Streaming generation failed.",
            })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --------------------------------------------------
# Routes
# --------------------------------------------------

router = APIRouter()


@router.get("/health")
def health_check(controller: RAGController = Depends(get_controller)):
    return {
        "status": "ok",
        "chunks_loaded": controller.total_chunks,
        "embedding_model": retrieve.MODEL_NAME,
        "collection": retrieve.COLLECTION_NAME,
    }


@router.get(
    "/api/conversations",
    response_model=ConversationListResponse,
    dependencies=[Depends(verify_rag_api_key)],
)
def list_conversations_route(user_id: str = Depends(get_current_user_id)):
    conversations = chat_repository.get_user_conversations(user_id)
    return ConversationListResponse(
        conversations=[ConversationItem(**item) for item in conversations]
    )


@router.post(
    "/api/conversations",
    response_model=ConversationItem,
    status_code=201,
    dependencies=[Depends(verify_rag_api_key)],
)
def create_conversation_route(
    payload: CreateConversationRequest = Body(default_factory=CreateConversationRequest),
    user_id: str = Depends(get_current_user_id),
):
    title = (payload.title or "").strip() or "New Conversation"
    created = chat_repository.create_conversation(user_id=user_id, title=title)
    return ConversationItem(**created)


@router.get(
    "/api/conversations/{conversation_id}/messages",
    response_model=MessagesResponse,
    dependencies=[Depends(verify_rag_api_key)],
)
def get_conversation_messages_route(
    conversation_id: str,
    user_id: str = Depends(get_current_user_id),
):
    try:
        conversation = chat_repository.get_conversation(conversation_id, user_id)
        messages = chat_repository.get_conversation_messages(conversation_id, user_id)
    except ValueError as exc:
        _handle_repo_error(exc)

    return MessagesResponse(
        conversation=ConversationItem(**conversation),
        messages=[MessageItem(**msg) for msg in messages],
    )


@router.delete(
    "/api/conversations/{conversation_id}",
    response_model=DeleteConversationResponse,
    dependencies=[Depends(verify_rag_api_key)],
)
def delete_conversation_route(
    conversation_id: str,
    user_id: str = Depends(get_current_user_id),
):
    try:
        chat_repository.delete_conversation(conversation_id, user_id)
    except ValueError as exc:
        _handle_repo_error(exc)

    return DeleteConversationResponse(deleted=True, id=conversation_id)


@router.post("/quiz/generate", response_model=QuizGenerateResponse, dependencies=[Depends(verify_rag_api_key)])
@router.post("/api/quiz/generate", response_model=QuizGenerateResponse, dependencies=[Depends(verify_rag_api_key)])
def generate_quiz_route(
    payload: QuizGenerateRequest,
    controller: RAGController = Depends(get_controller),
):
    """Generate NCERT-grounded, MongoDB-ready MCQ questions tailored to student band and topic."""
    topic_label = (
        payload.topic.replace("-", " ")
        if payload.topic and payload.topic not in {"mixed", "all"}
        else "climate biodiversity water energy waste pollution sustainability"
    )
    band_hint = {
        "explorer": "NCERT Class 6 7 8 basics",
        "achiever": "NCERT Class 9 10 11 12 science",
        "innovator": "environmental engineering ecosystems policy",
    }.get(payload.band, "NCERT environmental science")

    search_query = f"{topic_label} {band_hint}"
    try:
        candidates = controller.hybrid.search([search_query])
        ranked = rerank_chunks(search_query, candidates, top_n=5)
        context, sources = build_context(ranked, max_context_chars=6500)
    except Exception:
        context, sources = "", []

    try:
        generated = generate_quiz_questions(
            band=payload.band,
            grade=payload.grade,
            topic=payload.topic,
            count=payload.count,
            context=context,
            sources=sources,
            exclude_questions=payload.exclude_questions,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Quiz generation failed: {exc}") from exc

    return QuizGenerateResponse(questions=generated, generated_count=len(generated))


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_rag_api_key)])
def ask_route(
    payload: AskRequest,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    controller: RAGController = Depends(get_controller),
):
    """Endpoint consumed by web-garage-server/controllers/chatController.js."""
    user_id = (x_user_id or "").strip()
    if payload.conversation_id:
        if not user_id:
            raise HTTPException(status_code=401, detail="Authenticated user ID is required for conversations.")
        question = controller._resolve_question(payload)
        return _invoke_persistent_rag(
            question=question,
            band=payload.band,
            user_id=user_id,
            conversation_id=payload.conversation_id,
        )
    return controller.handle_ask(payload)


@router.post("/ask/stream", dependencies=[Depends(verify_rag_api_key)])
def ask_stream_route(
    payload: AskRequest,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    controller: RAGController = Depends(get_controller),
):
    """SSE token-streaming endpoint consumed by web-garage-server/controllers/chatController.js."""
    user_id = (x_user_id or "").strip()
    if not user_id:
        raise HTTPException(status_code=401, detail="Authenticated user ID is required for streaming.")
    question = controller._resolve_question(payload)
    return _prepare_persistent_stream(
        question=question,
        band=payload.band,
        user_id=user_id,
        conversation_id=payload.conversation_id,
    )


@router.post("/chat/stream", dependencies=[Depends(verify_rag_api_key)])
@router.post("/api/chat/stream", dependencies=[Depends(verify_rag_api_key)])
def chat_stream_route(
    payload: AskRequest,
    user_id: str = Depends(get_current_user_id),
    controller: RAGController = Depends(get_controller),
):
    """Frontend-compatible SSE token-streaming endpoint backed by LangGraph + Neon PostgreSQL."""
    question = controller._resolve_question(payload)
    return _prepare_persistent_stream(
        question=question,
        band=payload.band,
        user_id=user_id,
        conversation_id=payload.conversation_id,
    )


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_rag_api_key)])
@router.post("/api/chat", response_model=ChatResponse, dependencies=[Depends(verify_rag_api_key)])
def chat_route(
    payload: AskRequest,
    user_id: str = Depends(get_current_user_id),
    controller: RAGController = Depends(get_controller),
):
    """Frontend-compatible persistent endpoint backed by LangGraph + Neon PostgreSQL."""
    question = controller._resolve_question(payload)
    result = _invoke_persistent_rag(
        question=question,
        band=payload.band,
        user_id=user_id,
        conversation_id=payload.conversation_id,
    )
    return ChatResponse(
        reply=result.answer,
        enoughContext=result.enough_context,
        sources=result.sources,
        followUps=result.follow_ups,
        standalone_question=result.standalone_question,
        band=result.band,
        query_classification=result.query_classification,
        retrieval_strategy=result.retrieval_strategy,
        conversation_id=result.conversation_id,
        conversation=result.conversation,
    )


app = FastAPI(
    title="EcoLearn RAG Service",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CLIENT_ORIGIN",
        "http://localhost:5173,http://localhost:5174,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("RAG_PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
