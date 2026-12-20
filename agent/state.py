from typing import Any, Dict, List, TypedDict
from langchain_core.messages import BaseMessage


class RAGState(TypedDict, total=False):
    # User & session identifiers
    user_id: str
    conversation_id: str

    # Input & query analysis
    question: str
    standalone_question: str
    intent: str
    query_type: str
    needs_retrieval: bool
    rewritten_query: str
    search_queries: List[str]

    # Conversation memory & summarization
    chat_history: List[BaseMessage]
    conversation_summary: str
    summarization_threshold: int
    recent_messages_to_keep: int
    summarization_retries: int
    summarized_message_count: int
    summarization_applied: bool

    # Adaptive retrieval & grading
    retrieval_attempts: int
    max_retrieval_attempts: int
    attempted_queries: List[str]
    retrieved_chunks: List[Dict[str, Any]]
    reranked_chunks: List[Dict[str, Any]]
    relevant_chunks: List[Dict[str, Any]]
    irrelevant_chunks: List[Dict[str, Any]]
    evidence_sufficient: bool
    grading_reason: str

    # Context & generation
    response_type: str
    context: str
    sources: List[Dict[str, Any]]
    answer: str

    # Bounded answer verification
    answer_grounded: bool
    verification_feedback: str
    verification_attempts: int
    max_verification_attempts: int

    # Execution metrics
    trace: Dict[str, Any]
