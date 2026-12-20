# agent/nodes.py

import re
import time
from pathlib import Path
from typing import Any, Dict

import chromadb
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.config import get_stream_writer
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

import retrieve
from agent.state import RAGState
from database.chat_repository import (
    get_conversation_context_state,
    save_message,
    update_conversation_summary,
)
from generation import (
    build_context,
    generate_answer,
    generate_answer_stream,
    grade_retrieved_chunks,
    rerank_chunks,
    summarize_conversation_messages,
    verify_grounded_answer,
)
from retrieve import (
    COLLECTION_NAME,
    MODEL_NAME,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    load_chunks,
)

BASE_DIR = Path(__file__).resolve().parent.parent
_hybrid = None

DEFAULT_SUMMARIZATION_THRESHOLD = 10
DEFAULT_RECENT_MESSAGES_TO_KEEP = 5
DEFAULT_SUMMARIZATION_RETRIES = 1

_DIRECT_GREETING_RE = re.compile(
    r"^(hi+|hello+|hey+|hlo+|good\s+(morning|afternoon|evening|night)|"
    r"how\s+are\s+you(\s+doing)?|what\s+is\s+your\s+name|who\s+are\s+you|"
    r"thank\s*you|thanks|ty|ok|okay|bye|goodbye|see\s+you)[!?. ]*$",
    re.IGNORECASE,
)

_META_CONVERSATION_RE = re.compile(
    r"^(what\s+(did\s+i|was\s+(the\s+)?(first|last|previous)\s+(question|thing))|"
    r"summarize\s+(our|this|the)\s+(chat|conversation)|"
    r"repeat\s+(my|your)\s+(last|previous)\s+(question|answer))[?!. ]*$",
    re.IGNORECASE,
)


class QueryAnalysis(BaseModel):
    intent: str
    query_type: str
    needs_retrieval: bool
    response_type: str


def set_hybrid_retriever(hybrid_instance):
    """Allow FastAPI server startup to share its initialized HybridRetriever."""
    global _hybrid
    _hybrid = hybrid_instance


def get_hybrid_retriever():
    global _hybrid
    if _hybrid is None:
        if not retrieve.INPUT_FILE.is_absolute():
            retrieve.INPUT_FILE = BASE_DIR / retrieve.INPUT_FILE
        db_path = Path(retrieve.DB_PATH)
        if not db_path.is_absolute():
            retrieve.DB_PATH = str(BASE_DIR / db_path)

        chunks = load_chunks()
        model = SentenceTransformer(MODEL_NAME, device="cpu")
        client = chromadb.PersistentClient(path=retrieve.DB_PATH)
        collection = client.get_collection(name=COLLECTION_NAME)
        dense = DenseRetriever(model, collection)
        bm25 = BM25Retriever(chunks)
        _hybrid = HybridRetriever(dense, bm25)
    return _hybrid


def _safe_stream_writer():
    try:
        return get_stream_writer()
    except Exception:
        return lambda _data: None


# --------------------------------------------------
# HISTORY & PERSISTENCE NODES
# --------------------------------------------------

def load_conversation_node(state: RAGState) -> Dict[str, Any]:
    """Load persisted summary, summary cursor, and unsummarized turns from Neon PostgreSQL."""
    conversation_id = state["conversation_id"]
    user_id = state["user_id"]

    ctx_state = get_conversation_context_state(
        conversation_id=conversation_id,
        user_id=user_id,
    )

    return {
        "chat_history": ctx_state["messages"],
        "conversation_summary": ctx_state["summary"],
        "summarized_message_count": ctx_state["summarized_count"],
    }


def summarization_node(state: RAGState) -> Dict[str, Any]:
    """Cumulatively summarize older messages when unsummarized history reaches threshold."""
    history = list(state.get("chat_history") or [])
    if not history:
        return {"summarization_applied": False}

    raw_threshold = state.get("summarization_threshold")
    threshold = DEFAULT_SUMMARIZATION_THRESHOLD if raw_threshold is None else int(raw_threshold)

    raw_keep = state.get("recent_messages_to_keep")
    keep_recent = DEFAULT_RECENT_MESSAGES_TO_KEEP if raw_keep is None else max(0, int(raw_keep))

    raw_retries = state.get("summarization_retries")
    retries = DEFAULT_SUMMARIZATION_RETRIES if raw_retries is None else max(0, int(raw_retries))

    if len(history) < threshold or len(history) <= keep_recent:
        return {"summarization_applied": False}

    existing_summary = state.get("conversation_summary") or ""
    summarized_offset = max(0, int(state.get("summarized_message_count") or 0))

    if keep_recent > 0:
        older_messages = list(history[:-keep_recent])
        preserved_recent = list(history[-keep_recent:])
    else:
        older_messages = list(history)
        preserved_recent = []

    if not older_messages:
        return {"summarization_applied": False}

    try:
        new_summary = summarize_conversation_messages(
            existing_summary=existing_summary,
            messages=older_messages,
            max_retries=retries,
        )
        new_cursor = summarized_offset + len(older_messages)

        conv_id = state.get("conversation_id")
        user_id = state.get("user_id")
        if conv_id and user_id:
            update_conversation_summary(
                conversation_id=conv_id,
                user_id=user_id,
                summary=new_summary,
                summarized_count=new_cursor,
            )

        return {
            "conversation_summary": new_summary,
            "chat_history": preserved_recent,
            "summarized_message_count": new_cursor,
            "summarization_applied": True,
        }
    except Exception as exc:
        print(f"Conversation summarization skipped safely: {exc}")
        return {"summarization_applied": False}


def save_human_message_node(state: RAGState) -> Dict[str, Any]:
    """Persist the incoming human message once in Neon PostgreSQL."""
    human_message = HumanMessage(content=state["question"])
    save_message(
        conversation_id=state["conversation_id"],
        user_id=state["user_id"],
        message=human_message,
    )
    return {}


def save_ai_message_node(state: RAGState) -> Dict[str, Any]:
    """Persist the final AI answer and sources once in Neon PostgreSQL."""
    ai_message = AIMessage(content=state["answer"])
    save_message(
        conversation_id=state["conversation_id"],
        user_id=state["user_id"],
        message=ai_message,
        sources=state.get("sources", []),
    )

    trace = dict(state.get("trace") or {})
    started_at = trace.pop("started_at", None)
    if isinstance(started_at, (int, float)):
        trace["duration_ms"] = int((time.perf_counter() - started_at) * 1000)

    return {"trace": trace}


# --------------------------------------------------
# QUERY UNDERSTANDING & REWRITING
# --------------------------------------------------

def understand_query_node(state: RAGState) -> Dict[str, Any]:
    """Analyze intent, history dependency, and retrieval necessity deterministically first."""
    question = (state.get("question") or "").strip()
    chat_history = state.get("chat_history") or []
    summary = (state.get("conversation_summary") or "").strip()

    trace = dict(state.get("trace") or {})
    trace["started_at"] = time.perf_counter()
    trace.setdefault("retrieval_attempts", 0)
    trace.setdefault("docs_retrieved", 0)
    trace.setdefault("relevant_docs", 0)
    trace.setdefault("query_rewritten", False)
    trace.setdefault("answer_corrected", False)
    trace["summarization_applied"] = bool(state.get("summarization_applied", False))

    has_history = bool(chat_history or summary)

    if _DIRECT_GREETING_RE.match(question):
        analysis = QueryAnalysis(
            intent="greeting",
            query_type="DIRECT",
            needs_retrieval=False,
            response_type="direct",
        )
    elif has_history and _META_CONVERSATION_RE.match(question):
        analysis = QueryAnalysis(
            intent="conversational",
            query_type="DIRECT",
            needs_retrieval=False,
            response_type="direct",
        )
    else:
        classification = retrieve.classify_query(question)
        features = classification.get("features", {})
        word_count = len(question.split())
        is_follow_up = bool(
            has_history
            and (
                features.get("context_reference")
                or features.get("ambiguous_reference")
                or word_count <= 7
            )
        )
        analysis = QueryAnalysis(
            intent="follow_up" if is_follow_up else "ncert_query",
            query_type=classification.get("query_type", "GENERAL"),
            needs_retrieval=True,
            response_type="grounded",
        )

    return {
        "intent": analysis.intent,
        "query_type": analysis.query_type,
        "needs_retrieval": analysis.needs_retrieval,
        "response_type": analysis.response_type,
        "retrieval_attempts": 0,
        "max_retrieval_attempts": state.get("max_retrieval_attempts") or 2,
        "attempted_queries": [],
        "verification_attempts": 0,
        "max_verification_attempts": state.get("max_verification_attempts") or 1,
        "verification_feedback": "",
        "evidence_sufficient": False,
        "relevant_chunks": [],
        "irrelevant_chunks": [],
        "sources": [],
        "trace": trace,
    }


def _build_contextual_planning_input(
    question: str,
    chat_history: list,
    summary: str,
    attempted_queries: list[str] | None = None,
    grading_reason: str = "",
) -> str:
    turns = []
    if summary and summary.strip():
        turns.append(f"Summary: {summary.strip()}")
    for msg in chat_history[-4:]:
        content = getattr(msg, "content", None)
        if content is None and isinstance(msg, dict):
            content = msg.get("content", "")
        if not content or not str(content).strip():
            continue
        role_label = (
            "student"
            if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human"
            else "tutor"
        )
        turns.append(f"{role_label}: {str(content).strip()[:500]}")

    parts = []
    if turns:
        parts.append("Recent conversation:\n" + "\n".join(turns))
    if attempted_queries:
        parts.append(
            "Previous search queries with insufficient NCERT evidence (generate different, broader keywords): "
            + "; ".join(attempted_queries)
        )
    if grading_reason:
        parts.append(f"Grading feedback: {grading_reason}")
    parts.append(f"Current question: {question}")
    return "\n\n".join(parts)


def rewrite_query_node(state: RAGState) -> Dict[str, Any]:
    """Produce standalone search queries only when needed (follow-ups, complex, or retry)."""
    question = state["question"]
    chat_history = state.get("chat_history") or []
    summary = state.get("conversation_summary") or ""
    attempts = state.get("retrieval_attempts") or 0
    attempted = list(state.get("attempted_queries") or [])
    attempted_lower = {q.strip().lower() for q in attempted}
    trace = dict(state.get("trace") or {})

    classification = retrieve.classify_query(question)
    is_retry = attempts > 0
    should_call_planner = (
        is_retry
        or state.get("intent") == "follow_up"
        or bool(classification.get("needs_llm"))
        or bool(classification.get("features", {}).get("context_reference"))
    )

    if not should_call_planner:
        return {
            "rewritten_query": question,
            "standalone_question": question,
            "search_queries": [question] if question.strip().lower() not in attempted_lower else [],
            "trace": trace,
        }

    planning_input = _build_contextual_planning_input(
        question=question,
        chat_history=chat_history,
        summary=summary,
        attempted_queries=attempted if is_retry else None,
        grading_reason=state.get("grading_reason", "") if is_retry else "",
    )
    planner_class = dict(classification)
    if is_retry or state.get("intent") == "follow_up":
        planner_class["query_type"] = "AMBIGUOUS"

    plan = retrieve.llm_query_planner(planning_input, planner_class)
    raw_queries = [
        q.strip()
        for q in (plan.get("queries") or [])
        if isinstance(q, str) and q.strip()
    ]

    novel_queries = [q for q in raw_queries if q.lower() not in attempted_lower]

    if is_retry and not novel_queries:
        # Deterministic keyword broadening if planner failed or repeated old queries
        words = [w for w in re.findall(r"\b[a-zA-Z]{4,}\b", question.lower()) if w not in {"what", "when", "where", "which", "explain", "describe", "about"}]
        broad_query = f"NCERT science {' '.join(words[:5])}".strip() if words else ""
        if broad_query and broad_query.lower() not in attempted_lower:
            novel_queries = [broad_query]

    if not is_retry and not novel_queries and question.strip().lower() not in attempted_lower:
        novel_queries = [question]

    rewritten = novel_queries[0] if novel_queries else (state.get("rewritten_query") or question)
    if rewritten.strip().lower() != question.strip().lower():
        trace["query_rewritten"] = True

    if not novel_queries and is_retry:
        # Prevent redundant retrieval loop when no novel queries remain
        return {
            "rewritten_query": rewritten,
            "standalone_question": rewritten,
            "search_queries": [],
            "response_type": "qualified",
            "trace": trace,
        }

    return {
        "rewritten_query": rewritten,
        "standalone_question": rewritten,
        "search_queries": novel_queries,
        "trace": trace,
    }


# --------------------------------------------------
# RETRIEVAL, RERANKING, GRADING & CONTEXT NODES
# --------------------------------------------------

def retrieve_node(state: RAGState) -> Dict[str, Any]:
    """Run existing HybridRetriever (Dense + BM25 + RRF) for active queries."""
    writer = _safe_stream_writer()
    writer({"type": "status", "stage": "retrieving"})

    search_queries = list(state.get("search_queries") or [state["question"]])
    attempted = list(state.get("attempted_queries") or [])
    for q in search_queries:
        if q not in attempted:
            attempted.append(q)

    retrieved_chunks = get_hybrid_retriever().search(search_queries)
    attempts = (state.get("retrieval_attempts") or 0) + 1

    trace = dict(state.get("trace") or {})
    trace["retrieval_attempts"] = attempts
    trace["docs_retrieved"] = len(retrieved_chunks)

    return {
        "retrieved_chunks": retrieved_chunks,
        "attempted_queries": attempted,
        "retrieval_attempts": attempts,
        "standalone_question": state.get("rewritten_query") or state["question"],
        "trace": trace,
    }


def rerank_node(state: RAGState) -> Dict[str, Any]:
    """Rerank hybrid candidates using existing cross-encoder reranker."""
    query = state.get("rewritten_query") or state.get("standalone_question") or state["question"]
    retrieved_chunks = state.get("retrieved_chunks") or []

    reranked_chunks = rerank_chunks(
        query=query,
        retrieved_chunks=retrieved_chunks,
        top_n=5,
    )

    return {"reranked_chunks": reranked_chunks}


def grade_documents_node(state: RAGState) -> Dict[str, Any]:
    """Grade top reranked chunks and decide evidence sufficiency."""
    writer = _safe_stream_writer()
    writer({"type": "status", "stage": "grading"})

    query = state.get("rewritten_query") or state["question"]
    reranked = state.get("reranked_chunks") or []
    attempts = state.get("retrieval_attempts") or 1
    max_attempts = state.get("max_retrieval_attempts") or 2

    grade = grade_retrieved_chunks(query=query, chunks=reranked)
    relevant_set = set(grade.relevant_indices)
    relevant = [c for idx, c in enumerate(reranked) if idx in relevant_set]
    irrelevant = [c for idx, c in enumerate(reranked) if idx not in relevant_set]

    sufficient = bool(grade.evidence_sufficient and relevant)
    response_type = state.get("response_type") or "grounded"
    if not sufficient and attempts >= max_attempts:
        response_type = "qualified"

    trace = dict(state.get("trace") or {})
    trace["relevant_docs"] = len(relevant)

    return {
        "relevant_chunks": relevant,
        "irrelevant_chunks": irrelevant,
        "evidence_sufficient": sufficient,
        "grading_reason": grade.reason,
        "response_type": response_type,
        "trace": trace,
    }


def format_sources(raw_sources: list[dict], reference_chunks: list[dict]) -> list[dict]:
    """Enrich raw build_context sources with breadcrumb, chunk_id, n, and page_label."""
    formatted = []

    for idx, src in enumerate(raw_sources, start=1):
        matched_chunk = next(
            (
                chunk
                for chunk in reference_chunks
                if chunk.get("metadata", {}).get("source") == src.get("source")
                and chunk.get("metadata", {}).get("chapter") == src.get("chapter")
                and chunk.get("metadata", {}).get("page_start", "?") == src.get("page_start", "?")
            ),
            None,
        )
        meta = matched_chunk.get("metadata", {}) if matched_chunk else {}
        chunk_id = (
            (matched_chunk.get("id") if matched_chunk else None)
            or meta.get("chunk_id")
            or f"{src.get('source', 'source')}-{src.get('source_id', idx)}"
        )

        cls_val = meta.get("class")
        subject_val = meta.get("subject")
        breadcrumb_parts = []
        if cls_val:
            breadcrumb_parts.append(f"Class {cls_val}")
        if subject_val and subject_val != "unknown":
            breadcrumb_parts.append(str(subject_val))
        breadcrumb_parts.append(str(src.get("chapter") or src.get("source") or "NCERT"))
        breadcrumb = " > ".join(breadcrumb_parts)

        p_start = src.get("page_start", "?")
        p_end = src.get("page_end", p_start)
        page_label = str(p_start) if p_start == p_end else f"{p_start}-{p_end}"

        formatted.append({
            "n": idx,
            "source_id": str(src.get("source_id", f"S{idx}")),
            "chunk_id": str(chunk_id),
            "breadcrumb": breadcrumb,
            "page_label": page_label,
            "source": str(src.get("source", "Unknown source")),
            "chapter": str(src.get("chapter", "Unknown chapter")),
            "page_start": p_start,
            "page_end": p_end,
        })

    return formatted


def context_node(state: RAGState) -> Dict[str, Any]:
    """Build grounded or qualified context + formatted citations."""
    response_type = state.get("response_type") or "grounded"
    relevant = state.get("relevant_chunks") or []
    reranked = state.get("reranked_chunks") or []

    if response_type == "qualified":
        selected_chunks = relevant
    else:
        selected_chunks = relevant or reranked

    context, raw_sources = build_context(
        selected_chunks,
        max_context_chars=14000,
    )
    sources = format_sources(raw_sources, selected_chunks)
    writer = _safe_stream_writer()
    writer({
        "type": "sources",
        "sources": sources,
        "standalone_question": state.get("standalone_question") or state["question"],
    })

    return {
        "context": context,
        "sources": sources,
    }


# --------------------------------------------------
# GENERATION & BOUNDED VERIFICATION
# --------------------------------------------------

def generate_node(state: RAGState) -> Dict[str, Any]:
    """Stream tokens using existing Groq generator (supports direct, grounded, qualified)."""
    question = state["question"]
    context = state.get("context") or ""
    chat_history = state.get("chat_history") or []
    conversation_summary = state.get("conversation_summary") or ""
    response_type = state.get("response_type") or "grounded"
    feedback = state.get("verification_feedback") or ""
    verif_attempts = state.get("verification_attempts") or 0

    writer = _safe_stream_writer()
    writer({"type": "status", "stage": "generating"})

    is_correction_pass = verif_attempts > 0
    parts = []
    for token in generate_answer_stream(
        query=question,
        context=context,
        chat_history=chat_history,
        conversation_summary=conversation_summary,
        response_type=response_type,
        verification_feedback=feedback,
    ):
        parts.append(token)
        if not is_correction_pass:
            writer({"type": "token", "token": token})

    answer = "".join(parts) or generate_answer(
        query=question,
        context=context,
        chat_history=chat_history,
        conversation_summary=conversation_summary,
        response_type=response_type,
        verification_feedback=feedback,
    )

    if is_correction_pass:
        writer({"type": "replace_answer", "reply": answer})

    return {"answer": answer}


def verify_answer_node(state: RAGState) -> Dict[str, Any]:
    """Verify grounding & citations with at most one bounded correction retry."""
    response_type = state.get("response_type") or "grounded"
    attempts = state.get("verification_attempts") or 0
    max_attempts = state.get("max_verification_attempts") or 1

    if response_type == "direct" or attempts >= max_attempts:
        return {"answer_grounded": True}

    result = verify_grounded_answer(
        query=state["question"],
        answer=state.get("answer") or "",
        context=state.get("context") or "",
        sources=state.get("sources") or [],
        evidence_sufficient=bool(state.get("evidence_sufficient", False)),
    )

    if result.grounded and result.addresses_question:
        return {"answer_grounded": True, "verification_feedback": ""}

    trace = dict(state.get("trace") or {})
    trace["answer_corrected"] = True
    return {
        "answer_grounded": False,
        "verification_feedback": result.feedback or "Keep claims strictly grounded in retrieved context.",
        "verification_attempts": attempts + 1,
        "trace": trace,
    }


# --------------------------------------------------
# CONDITIONAL ROUTING FUNCTIONS
# --------------------------------------------------

def route_after_understanding(state: RAGState) -> str:
    return "direct" if not state.get("needs_retrieval", True) else "retrieve"


def route_after_rewrite(state: RAGState) -> str:
    if not state.get("search_queries"):
        return "qualified"
    return "retrieve"


def route_after_grading(state: RAGState) -> str:
    if state.get("evidence_sufficient"):
        return "sufficient"
    attempts = state.get("retrieval_attempts") or 0
    max_attempts = state.get("max_retrieval_attempts") or 2
    if attempts < max_attempts:
        return "retry"
    return "qualified"


def route_after_verification(state: RAGState) -> str:
    if state.get("answer_grounded", True):
        return "save"
    attempts = state.get("verification_attempts") or 0
    max_attempts = state.get("max_verification_attempts") or 1
    if attempts <= max_attempts and state.get("verification_feedback"):
        return "retry"
    return "save"


# Backward-compatible alias for build_traditional_rag_graph / legacy callers
generation_node = generate_node
