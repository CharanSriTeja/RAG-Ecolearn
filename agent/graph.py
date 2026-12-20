# agent/graph.py

from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    context_node,
    generate_node,
    grade_documents_node,
    load_conversation_node,
    rerank_node,
    retrieve_node,
    rewrite_query_node,
    route_after_grading,
    route_after_rewrite,
    route_after_understanding,
    route_after_verification,
    save_ai_message_node,
    save_human_message_node,
    summarization_node,
    understand_query_node,
    verify_answer_node,
)
from agent.state import RAGState


def build_rag_graph():
    """Build the adaptive Agentic RAG StateGraph with conditional routing and bounded retries."""
    workflow = StateGraph(RAGState)

    # Register nodes
    workflow.add_node("load_history", load_conversation_node)
    workflow.add_node("summarize_history", summarization_node)
    workflow.add_node("save_human", save_human_message_node)
    workflow.add_node("understand_query", understand_query_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("context", context_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify_answer", verify_answer_node)
    workflow.add_node("save_ai", save_ai_message_node)

    # Initial conversation load + summarization + single human persistence + understanding
    workflow.add_edge(START, "load_history")
    workflow.add_edge("load_history", "summarize_history")
    workflow.add_edge("summarize_history", "save_human")
    workflow.add_edge("save_human", "understand_query")

    # Query routing: direct response vs knowledge retrieval
    workflow.add_conditional_edges(
        "understand_query",
        route_after_understanding,
        {
            "direct": "generate",
            "retrieve": "rewrite_query",
        },
    )

    # Guard against repeating identical queries on retry
    workflow.add_conditional_edges(
        "rewrite_query",
        route_after_rewrite,
        {
            "retrieve": "retrieve",
            "qualified": "context",
        },
    )

    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "grade_documents")

    # Evidence decision: sufficient -> context; insufficient & retry left -> rewrite; else qualified
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "sufficient": "context",
            "retry": "rewrite_query",
            "qualified": "context",
        },
    )

    workflow.add_edge("context", "generate")
    workflow.add_edge("generate", "verify_answer")

    # Bounded answer verification (max 1 correction attempt)
    workflow.add_conditional_edges(
        "verify_answer",
        route_after_verification,
        {
            "retry": "generate",
            "save": "save_ai",
        },
    )

    workflow.add_edge("save_ai", END)

    return workflow.compile()


def build_traditional_rag_graph():
    """Preserved fixed linear RAG workflow for baseline comparison."""
    workflow = StateGraph(RAGState)
    workflow.add_node("load_history", load_conversation_node)
    workflow.add_node("summarize_history", summarization_node)
    workflow.add_node("save_human", save_human_message_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("context", context_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("save_ai", save_ai_message_node)

    workflow.add_edge(START, "load_history")
    workflow.add_edge("load_history", "summarize_history")
    workflow.add_edge("summarize_history", "save_human")
    workflow.add_edge("save_human", "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "context")
    workflow.add_edge("context", "generate")
    workflow.add_edge("generate", "save_ai")
    workflow.add_edge("save_ai", END)

    return workflow.compile()


# Default compiled Agentic RAG graph
rag_graph = build_rag_graph()
