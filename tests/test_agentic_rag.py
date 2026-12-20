import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(RAG_ROOT))

import generation  # noqa: E402
from agent import nodes  # noqa: E402
from agent.graph import build_traditional_rag_graph, rag_graph  # noqa: E402
from generation import AnswerVerificationResult, DocumentGradeResult  # noqa: E402


SAMPLE_CHUNKS = [
    {
        "id": "chunk-bio-1",
        "content": "Biodiversity refers to the variety of plants, animals, and microorganisms on Earth. It maintains ecosystem stability.",
        "metadata": {
            "chunk_id": "chunk-bio-1",
            "source": "class_12_BIODIVERSITY.pdf",
            "chapter": "Biodiversity and Conservation",
            "class": "12",
            "subject": "Biology",
            "page_start": 2,
            "page_end": 2,
        },
        "rrf_score": 0.032,
        "rerank_score": 4.5,
    },
    {
        "id": "chunk-irrelevant",
        "content": "Metallic minerals occur in igneous and metamorphic rocks.",
        "metadata": {
            "chunk_id": "chunk-irrelevant",
            "source": "class_10_Minerals.pdf",
            "chapter": "Minerals and Energy Resources",
            "class": "10",
            "subject": "Geography",
            "page_start": 5,
            "page_end": 5,
        },
        "rrf_score": 0.011,
        "rerank_score": -5.0,
    },
]


def _make_initial_state(question: str):
    return {
        "user_id": "user-test-1",
        "conversation_id": "conv-test-1",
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
    }


class TestAgenticRAGWorkflow(unittest.TestCase):
    def setUp(self):
        self.saved_records = []

        def fake_save_message(conversation_id, user_id, message, sources=None):
            role = "human" if isinstance(message, HumanMessage) else "ai"
            self.saved_records.append(
                {
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "role": role,
                    "content": message.content,
                    "sources": sources or [],
                }
            )
            return self.saved_records[-1]

        self.save_patch = patch.object(nodes, "save_message", side_effect=fake_save_message)
        self.ctx_patch = patch.object(
            nodes,
            "get_conversation_context_state",
            return_value={"summary": "", "summarized_count": 0, "messages": []},
        )
        self.update_summary_patch = patch.object(nodes, "update_conversation_summary", return_value=True)
        self.save_patch.start()
        self.ctx_patch.start()
        self.update_summary_patch.start()

    def tearDown(self):
        self.save_patch.stop()
        self.ctx_patch.stop()
        self.update_summary_patch.stop()

    def test_01_greeting_takes_direct_response_route(self):
        fake_hybrid = MagicMock()
        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(nodes, "generate_answer_stream", return_value=iter(["Hi! Ask me any science question."])),
        ):
            result = rag_graph.invoke(_make_initial_state("hello"))

        self.assertEqual(result["intent"], "greeting")
        self.assertFalse(result["needs_retrieval"])
        self.assertEqual(result["response_type"], "direct")
        self.assertEqual(result["retrieval_attempts"], 0)
        fake_hybrid.search.assert_not_called()
        self.assertEqual([r["role"] for r in self.saved_records], ["human", "ai"])

    def test_02_simple_ncert_question_retrieves_without_rewrite(self):
        fake_hybrid = MagicMock()
        fake_hybrid.search.return_value = [SAMPLE_CHUNKS[0]]

        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(nodes.retrieve, "llm_query_planner") as mock_planner,
            patch.object(nodes, "rerank_chunks", return_value=[SAMPLE_CHUNKS[0]]),
            patch.object(
                nodes,
                "grade_retrieved_chunks",
                return_value=DocumentGradeResult(relevant_indices=[0], evidence_sufficient=True, reason="Direct match"),
            ),
            patch.object(nodes, "generate_answer_stream", return_value=iter(["Biodiversity is the variety of life [S1]."])),
            patch.object(
                nodes,
                "verify_grounded_answer",
                return_value=AnswerVerificationResult(grounded=True, addresses_question=True, feedback="OK"),
            ),
        ):
            result = rag_graph.invoke(_make_initial_state("What is biodiversity?"))

        mock_planner.assert_not_called()
        self.assertTrue(result["needs_retrieval"])
        self.assertEqual(result["retrieval_attempts"], 1)
        self.assertTrue(result["evidence_sufficient"])
        self.assertEqual(len(result["sources"]), 1)

    def test_03_conversational_followup_triggers_query_rewriting(self):
        prior = [
            HumanMessage(content="What is biodiversity?"),
            AIMessage(content="Biodiversity is the variety of life on Earth."),
        ]
        fake_hybrid = MagicMock()
        fake_hybrid.search.return_value = [SAMPLE_CHUNKS[0]]

        with (
            patch.object(
                nodes,
                "get_conversation_context_state",
                return_value={"summary": "", "summarized_count": 0, "messages": prior},
            ),
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(
                nodes.retrieve,
                "llm_query_planner",
                return_value={"action": "rewrite", "queries": ["What are the advantages of biodiversity?"]},
            ) as mock_planner,
            patch.object(nodes, "rerank_chunks", return_value=[SAMPLE_CHUNKS[0]]),
            patch.object(
                nodes,
                "grade_retrieved_chunks",
                return_value=DocumentGradeResult(relevant_indices=[0], evidence_sufficient=True, reason="Relevant"),
            ),
            patch.object(nodes, "generate_answer_stream", return_value=iter(["It keeps ecosystems stable [S1]."])),
            patch.object(
                nodes,
                "verify_grounded_answer",
                return_value=AnswerVerificationResult(grounded=True, addresses_question=True, feedback="OK"),
            ),
        ):
            result = rag_graph.invoke(_make_initial_state("What are its advantages?"))

        mock_planner.assert_called_once()
        self.assertEqual(result["intent"], "follow_up")
        self.assertEqual(result["rewritten_query"], "What are the advantages of biodiversity?")
        fake_hybrid.search.assert_called_once_with(["What are the advantages of biodiversity?"])

    def test_04_complex_question_uses_hybrid_retrieval_with_decomposed_queries(self):
        fake_hybrid = MagicMock()
        fake_hybrid.search.return_value = [SAMPLE_CHUNKS[0]]

        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(
                nodes.retrieve,
                "llm_query_planner",
                return_value={
                    "action": "decompose",
                    "queries": ["renewable vs non-renewable energy", "environmental impact of energy resources"],
                },
            ),
            patch.object(nodes, "rerank_chunks", return_value=[SAMPLE_CHUNKS[0]]),
            patch.object(
                nodes,
                "grade_retrieved_chunks",
                return_value=DocumentGradeResult(relevant_indices=[0], evidence_sufficient=True, reason="Covered"),
            ),
            patch.object(nodes, "generate_answer_stream", return_value=iter(["Comparison answer [S1]."])),
            patch.object(
                nodes,
                "verify_grounded_answer",
                return_value=AnswerVerificationResult(grounded=True, addresses_question=True, feedback="OK"),
            ),
        ):
            result = rag_graph.invoke(
                _make_initial_state("Compare renewable and non-renewable energy sources and discuss their environmental impact")
            )

        self.assertEqual(result["query_type"], "COMPARISON")
        fake_hybrid.search.assert_called_once_with(
            ["renewable vs non-renewable energy", "environmental impact of energy resources"]
        )

    def test_05_06_07_irrelevant_triggers_bounded_retry_and_respects_limit(self):
        fake_hybrid = MagicMock()
        fake_hybrid.search.side_effect = [[SAMPLE_CHUNKS[1]], [SAMPLE_CHUNKS[0]]]

        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(
                nodes.retrieve,
                "llm_query_planner",
                return_value={"action": "rewrite", "queries": ["ecosystem biodiversity conservation NCERT"]},
            ),
            patch.object(nodes, "rerank_chunks", side_effect=[[SAMPLE_CHUNKS[1]], [SAMPLE_CHUNKS[0]]]),
            patch.object(
                nodes,
                "grade_retrieved_chunks",
                side_effect=[
                    DocumentGradeResult(relevant_indices=[], evidence_sufficient=False, reason="Off-topic mineral chunk"),
                    DocumentGradeResult(relevant_indices=[0], evidence_sufficient=True, reason="Now relevant"),
                ],
            ),
            patch.object(nodes, "generate_answer_stream", return_value=iter(["Biodiversity keeps ecosystems stable [S1]."])),
            patch.object(
                nodes,
                "verify_grounded_answer",
                return_value=AnswerVerificationResult(grounded=True, addresses_question=True, feedback="OK"),
            ),
        ):
            result = rag_graph.invoke(_make_initial_state("Explain biodiversity role in ecosystems"))

        self.assertEqual(result["retrieval_attempts"], 2)
        self.assertEqual(len(result["attempted_queries"]), 2)
        self.assertNotEqual(result["attempted_queries"][0], result["attempted_queries"][1])
        self.assertTrue(result["evidence_sufficient"])
        self.assertEqual(result["response_type"], "grounded")

    def test_08_answer_verification_failure_triggers_single_bounded_correction(self):
        fake_hybrid = MagicMock()
        fake_hybrid.search.return_value = [SAMPLE_CHUNKS[0]]

        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(nodes, "rerank_chunks", return_value=[SAMPLE_CHUNKS[0]]),
            patch.object(
                nodes,
                "grade_retrieved_chunks",
                return_value=DocumentGradeResult(relevant_indices=[0], evidence_sufficient=True, reason="Relevant"),
            ),
            patch.object(
                nodes,
                "generate_answer_stream",
                side_effect=[
                    iter(["Draft with bad citation [S99]."]),
                    iter(["Corrected grounded answer [S1]."]),
                ],
            ) as mock_gen,
            patch.object(
                nodes,
                "verify_grounded_answer",
                side_effect=[
                    AnswerVerificationResult(
                        grounded=False,
                        addresses_question=True,
                        unsupported_claims=["Invalid citation [S99]"],
                        feedback="Cite only [S1].",
                    ),
                ],
            ),
        ):
            result = rag_graph.invoke(_make_initial_state("What is biodiversity?"))

        self.assertEqual(mock_gen.call_count, 2)
        self.assertEqual(result["verification_attempts"], 1)
        self.assertEqual(result["answer"], "Corrected grounded answer [S1].")
        self.assertTrue(result["trace"]["answer_corrected"])
        self.assertEqual([r["role"] for r in self.saved_records], ["human", "ai"])

    def test_09_insufficient_evidence_after_retries_produces_qualified_answer(self):
        fake_hybrid = MagicMock()
        fake_hybrid.search.return_value = [SAMPLE_CHUNKS[1]]

        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(
                nodes.retrieve,
                "llm_query_planner",
                return_value={"action": "rewrite", "queries": ["quantum entanglement NCERT ecology"]},
            ),
            patch.object(nodes, "rerank_chunks", return_value=[SAMPLE_CHUNKS[1]]),
            patch.object(
                nodes,
                "grade_retrieved_chunks",
                return_value=DocumentGradeResult(relevant_indices=[], evidence_sufficient=False, reason="Not covered in NCERT"),
            ),
            patch.object(
                nodes,
                "generate_answer_stream",
                return_value=iter(["Available NCERT chapters do not cover this topic."]),
            ) as mock_gen,
        ):
            result = rag_graph.invoke(_make_initial_state("Explain quantum entanglement"))

        self.assertEqual(result["retrieval_attempts"], 2)
        self.assertFalse(result["evidence_sufficient"])
        self.assertEqual(result["response_type"], "qualified")
        self.assertEqual(result["sources"], [])
        self.assertEqual(mock_gen.call_args.kwargs["response_type"], "qualified")

    def test_10_11_single_persistence_and_sources_saved_with_ai(self):
        fake_hybrid = MagicMock()
        fake_hybrid.search.return_value = [SAMPLE_CHUNKS[0]]

        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(nodes, "rerank_chunks", return_value=[SAMPLE_CHUNKS[0]]),
            patch.object(
                nodes,
                "grade_retrieved_chunks",
                return_value=DocumentGradeResult(relevant_indices=[0], evidence_sufficient=True, reason="Good"),
            ),
            patch.object(nodes, "generate_answer_stream", return_value=iter(["Answer [S1]."])),
            patch.object(
                nodes,
                "verify_grounded_answer",
                return_value=AnswerVerificationResult(grounded=True, addresses_question=True, feedback="OK"),
            ),
        ):
            rag_graph.invoke(_make_initial_state("Define biodiversity"))

        self.assertEqual(len(self.saved_records), 2)
        self.assertEqual(self.saved_records[0]["role"], "human")
        self.assertEqual(self.saved_records[1]["role"], "ai")
        self.assertEqual(len(self.saved_records[1]["sources"]), 1)
        self.assertEqual(self.saved_records[1]["sources"][0]["source_id"], "S1")

    def test_12_traditional_rag_functions_and_graph_still_work(self):
        fake_hybrid = MagicMock()
        fake_hybrid.search.return_value = [SAMPLE_CHUNKS[0]]

        with (
            patch.object(generation, "rerank_chunks", return_value=[SAMPLE_CHUNKS[0]]),
            patch.object(generation, "generate_answer", return_value="Traditional answer [S1]."),
        ):
            classic = generation.complete_rag_answer("What is biodiversity?", [SAMPLE_CHUNKS[0]])
        self.assertEqual(classic["answer"], "Traditional answer [S1].")
        self.assertEqual(len(classic["sources"]), 1)

        traditional_graph = build_traditional_rag_graph()
        with (
            patch.object(nodes, "get_hybrid_retriever", return_value=fake_hybrid),
            patch.object(nodes, "rerank_chunks", return_value=[SAMPLE_CHUNKS[0]]),
            patch.object(nodes, "generate_answer_stream", return_value=iter(["Traditional graph answer [S1]."])),
        ):
            out = traditional_graph.invoke(_make_initial_state("What is biodiversity?"))
        self.assertEqual(out["answer"], "Traditional graph answer [S1].")


if __name__ == "__main__":
    unittest.main(verbosity=2)
