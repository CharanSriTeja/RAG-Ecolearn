
# agent/context_manager.py

from langchain_core.messages import trim_messages


def prepare_conversation_context(
    summary: str,
    messages: list,
    max_tokens: int = 1500
):

    # Keep recent messages within the token budget
    recent_messages = trim_messages(
        messages,
        max_tokens=max_tokens,
        strategy="last",
        token_counter="approximate",
        include_system=False,
        allow_partial=False
    )

    return {
        "summary": summary or "",
        "recent_messages": recent_messages
    }
