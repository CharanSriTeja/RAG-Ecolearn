import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(RAG_ROOT))

import generation  # noqa: E402
from agent import nodes  # noqa: E402
from database import chat_repository  # noqa: E402


def _build_messages(count: int, prefix: str = "M") -> list:
    msgs = []
    for i in range(1, count + 1):
        if i % 2 == 1:
            msgs.append(HumanMessage(content=f"{prefix} user question {i}"))
        else:
            msgs.append(AIMessage(content=f"{prefix} AI answer {i}"))
    return msgs


class TestConversationSummarization(unittest.TestCase):
    def test_01_empty_conversation_history(self):
        with patch.object(nodes, "summarize_conversation_messages") as mock_sum:
            out = nodes.summarization_node({"chat_history": [], "conversation_summary": ""})
        mock_sum.assert_not_called()
        self.assertEqual(out, {"summarization_applied": False})

    def test_02_history_below_threshold_keeps_messages_untouched(self):
        history = _build_messages(9)
        snapshot = list(history)
        with patch.object(nodes, "summarize_conversation_messages") as mock_sum:
            out = nodes.summarization_node({
                "chat_history": history,
                "conversation_summary": "",
                "summarization_threshold": 10,
                "recent_messages_to_keep": 5,
            })
        mock_sum.assert_not_called()
        self.assertEqual(out, {"summarization_applied": False})
        self.assertEqual(history, snapshot)

    def test_03_04_05_history_exceeding_threshold_summarizes_older_and_preserves_recent(self):
        history = _build_messages(12)
        structured_summary = (
            "Main conversation topic: Biodiversity and ecosystems\n"
            "User's objective: Prepare for Class 12 Biology exam\n"
            "Important facts and decisions: Discussed species richness and conservation\n"
            "Previously discussed information: Covered questions 1 to 7\n"
            "Unresolved questions: None\n"
            "Relevant technical details: In-situ vs ex-situ conservation"
        )

        with (
            patch.object(nodes, "summarize_conversation_messages", return_value=structured_summary) as mock_sum,
            patch.object(nodes, "update_conversation_summary") as mock_db_update,
        ):
            out = nodes.summarization_node({
                "user_id": "u1",
                "conversation_id": "c1",
                "chat_history": history,
                "conversation_summary": "",
                "summarized_message_count": 0,
                "summarization_threshold": 10,
                "recent_messages_to_keep": 5,
                "summarization_retries": 1,
            })

        self.assertTrue(out["summarization_applied"])
        self.assertEqual(out["conversation_summary"], structured_summary)
        self.assertEqual(len(out["chat_history"]), 5)
        self.assertEqual(out["chat_history"], history[-5:])
        self.assertEqual(out["summarized_message_count"], 7)
        # Ensure original input list was not mutated
        self.assertEqual(len(history), 12)
        mock_sum.assert_called_once()
        self.assertEqual(len(mock_sum.call_args.kwargs["messages"]), 7)
        mock_db_update.assert_called_once_with(
            conversation_id="c1",
            user_id="u1",
            summary=structured_summary,
            summarized_count=7,
        )

    def test_06_cumulative_summary_updates_without_resummarizing_old_messages(self):
        prev_summary = "Main conversation topic: Soil erosion\nUser's objective: Understand causes"
        # Represents messages 8..17 loaded after offset=7
        unsummarized_history = _build_messages(10, prefix="Batch2")

        with (
            patch.object(nodes, "summarize_conversation_messages", return_value="Updated cumulative summary") as mock_sum,
            patch.object(nodes, "update_conversation_summary") as mock_db_update,
        ):
            out = nodes.summarization_node({
                "user_id": "u1",
                "conversation_id": "c1",
                "chat_history": unsummarized_history,
                "conversation_summary": prev_summary,
                "summarized_message_count": 7,
                "summarization_threshold": 10,
                "recent_messages_to_keep": 5,
            })

        self.assertTrue(out["summarization_applied"])
        self.assertEqual(mock_sum.call_args.kwargs["existing_summary"], prev_summary)
        self.assertEqual(mock_sum.call_args.kwargs["messages"], unsummarized_history[:5])
        self.assertEqual(out["chat_history"], unsummarized_history[-5:])
        self.assertEqual(out["summarized_message_count"], 12)
        mock_db_update.assert_called_once_with(
            conversation_id="c1",
            user_id="u1",
            summary="Updated cumulative summary",
            summarized_count=12,
        )

    def test_07_summarization_retry_and_failure_without_message_loss(self):
        history = _build_messages(10)

        # Retry succeeds on 2nd Groq attempt (1 retry)
        with patch.object(
            generation.groq_client.chat.completions,
            "create",
            side_effect=[
                RuntimeError("Transient Groq timeout"),
                SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Main conversation topic: Water cycle"))]
                ),
            ],
        ) as mock_groq:
            summary = generation.summarize_conversation_messages("", history[:5], max_retries=1)
        self.assertIn("Main conversation topic: Water cycle", summary)
        self.assertEqual(mock_groq.call_count, 2)

        # Both attempts fail -> node skips safely without discarding messages or writing DB
        with (
            patch.object(generation.groq_client.chat.completions, "create", side_effect=RuntimeError("Groq down")),
            patch.object(nodes, "update_conversation_summary") as mock_db_update,
        ):
            out = nodes.summarization_node({
                "user_id": "u1",
                "conversation_id": "c1",
                "chat_history": history,
                "conversation_summary": "Existing kept summary",
                "summarization_threshold": 10,
                "recent_messages_to_keep": 5,
                "summarization_retries": 1,
            })
        self.assertEqual(out, {"summarization_applied": False})
        mock_db_update.assert_not_called()
        self.assertEqual(len(history), 10)

    def test_08_summary_persistence_and_retrieval_across_requests_neon(self):
        uid = f"sum_test_{uuid.uuid4().hex[:8]}"
        conv = chat_repository.create_conversation(user_id=uid, title="Summary Test")
        cid = conv["id"]
        try:
            for msg in _build_messages(10, prefix="Neon"):
                chat_repository.save_message(cid, uid, msg)

            # Request A: load 10 unsummarized messages -> summarize older 5, preserve recent 5
            loaded_1 = nodes.load_conversation_node({"conversation_id": cid, "user_id": uid})
            self.assertEqual(len(loaded_1["chat_history"]), 10)
            self.assertEqual(loaded_1["conversation_summary"], "")

            persisted_summary = (
                "Main conversation topic: NCERT Ecosystem\n"
                "User's objective: Learn trophic levels\n"
                "Important facts and decisions: Producers start food chains\n"
                "Previously discussed information: Neon messages 1-5\n"
                "Unresolved questions: None\n"
                "Relevant technical details: 10% energy law"
            )
            with patch.object(nodes, "summarize_conversation_messages", return_value=persisted_summary):
                sum_out = nodes.summarization_node({
                    "conversation_id": cid,
                    "user_id": uid,
                    "chat_history": loaded_1["chat_history"],
                    "conversation_summary": loaded_1["conversation_summary"],
                    "summarized_message_count": loaded_1["summarized_message_count"],
                    "summarization_threshold": 10,
                    "recent_messages_to_keep": 5,
                })
            self.assertTrue(sum_out["summarization_applied"])
            self.assertEqual(sum_out["summarized_message_count"], 5)

            # Save 1 new message; Request B should load persisted summary + 6 unsummarized messages (never re-loading 1..5)
            chat_repository.save_message(cid, uid, HumanMessage(content="Follow-up question 11"))
            loaded_2 = nodes.load_conversation_node({"conversation_id": cid, "user_id": uid})
            self.assertEqual(loaded_2["conversation_summary"], persisted_summary)
            self.assertEqual(loaded_2["summarized_message_count"], 5)
            self.assertEqual(len(loaded_2["chat_history"]), 6)
            self.assertEqual(loaded_2["chat_history"][-1].content, "Follow-up question 11")

            # Raw UI history in Neon still keeps all 11 messages
            all_rows = chat_repository.get_conversation_messages(cid, uid)
            self.assertEqual(len(all_rows), 11)
        finally:
            chat_repository.delete_conversation(cid, uid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
