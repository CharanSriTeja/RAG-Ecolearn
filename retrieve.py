
import os
import re
import json
from pathlib import Path
from collections import defaultdict

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from generation import complete_rag_answer

# Optional LLM
try:
    from groq import Groq
except ImportError:
    Groq = None


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

INPUT_FILE = Path("processed/chunks.jsonl")
DB_PATH = "./chroma_db"

COLLECTION_NAME = "ecolearn_bge_small"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

DENSE_TOP_K = 10
BM25_TOP_K = 10
FINAL_TOP_K = 5

RRF_K = 60

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

def load_chunks():

    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    return chunks


# --------------------------------------------------
# 2. QUERY CLASSIFICATION
# --------------------------------------------------


import re


def classify_query(query):

    text = query.lower().strip()

    words = re.findall(r"\b[\w'-]+\b", text)
    word_count = len(words)

    features = {
        "comparison": False,
        "multiple_tasks": False,
        "multiple_concepts": False,
        "reasoning": False,
        "context_reference": False,
        "ambiguous_reference": False,
        "definition_request": False
    }

    # 1. Comparison detection
    comparison_patterns = [
        r"\bcompare\b",
        r"\bdifference between\b",
        r"\bdistinguish between\b",
        r"\b\difference(s)?\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\bsimilarities and differences\b"
    ]

    features["comparison"] = any(
        re.search(pattern, text)
        for pattern in comparison_patterns
    )

    # 2. Multiple task detection
    task_patterns = [
        r"\bdefine\b",
        r"\bexplain\b",
        r"\blist\b",
        r"\bdescribe\b",
        r"\bdiscuss\b",
        r"\bidentify\b",
        r"\bmention\b",
        r"\badvantages\b",
        r"\bdisadvantages\b",
        r"\bcauses\b",
        r"\beffects\b"
    ]

    task_count = sum(
        bool(re.search(pattern, text))
        for pattern in task_patterns
    )

    conjunction_count = len(
        re.findall(r"\b(and|also|additionally)\b", text)
    )

    features["multiple_tasks"] = (
        task_count >= 2
        or (
            task_count >= 1
            and conjunction_count >= 2
        )
    )

    # 3. Multiple concept / relationship detection
    relationship_patterns = [
        r"\brelationship between\b",
        r"\binterconnection between\b",
        r"\binteractions between\b",
        r"\bhow .* affect\b",
        r"\bimpact of .* on\b",
        r"\beffect of .* on\b",
        r"\bdepends on\b"
    ]

    features["multiple_concepts"] = any(
        re.search(pattern, text)
        for pattern in relationship_patterns
    )

    # 4. Reasoning detection
    reasoning_patterns = [
        r"\bwhy\b",
        r"\bhow\b",
        r"\bexplain why\b",
        r"\bexplain how\b",
        r"\bwhat happens if\b",
        r"\bwhat would happen\b",
        r"\breason(s)?\b",
        r"\bjustify\b"
    ]

    features["reasoning"] = any(
        re.search(pattern, text)
        for pattern in reasoning_patterns
    )

    # 5. Context dependency
    context_patterns = [
        r"\bthis\b",
        r"\bthat\b",
        r"\bthese\b",
        r"\bthose\b",
        r"\bit\b",
        r"\bthey\b",
        r"\btheir\b",
        r"\bthe above\b",
        r"\bprevious\b"
    ]

    features["context_reference"] = any(
        re.search(pattern, text)
        for pattern in context_patterns
    )

    # 6. Potentially ambiguous references
    vague_patterns = [
        r"^(explain|describe|define|tell me about)\s+this[?.!]*$",
        r"^(explain|describe|define|tell me about)\s+that[?.!]*$",
        r"^(what about|and what about)\s+.+[?.!]*$",
        r"^(explain|describe)\s+it[?.!]*$",
        r"^(what is|explain)\s+its\s+\w+[?.!]*$"
    ]

    features["ambiguous_reference"] = any(
        re.search(pattern, text)
        for pattern in vague_patterns
    )

    # 7. Definition request
    features["definition_request"] = bool(
        re.search(
            r"\b(what is|what are|define|meaning of)\b",
            text
        )
    )

    # 8. Determine classification
    if features["ambiguous_reference"]:
        query_type = "AMBIGUOUS"

    elif features["comparison"]:
        query_type = "COMPARISON"

    elif features["multiple_tasks"]:
        query_type = "MULTI_PART"

    elif features["multiple_concepts"]:
        query_type = "MULTI_HOP"

    elif features["definition_request"]:
        query_type = "FACTUAL"

    elif features["reasoning"]:
        query_type = "CONCEPTUAL"

    else:
        query_type = "GENERAL"

    # 9. Estimate complexity
    complexity_score = 0

    complexity_score += int(word_count >= 20)
    complexity_score += int(features["comparison"])
    complexity_score += int(features["multiple_tasks"])
    complexity_score += int(features["multiple_concepts"])
    complexity_score += int(features["reasoning"])

    if complexity_score >= 3:
        complexity = "HIGH"

    elif complexity_score >= 1:
        complexity = "MEDIUM"

    else:
        complexity = "LOW"

    # 10. Decide additional processing
    needs_llm = (
        query_type == "AMBIGUOUS"
        or query_type in {"MULTI_PART", "MULTI_HOP"}
        or complexity == "HIGH"
    )

    return {
        "query_type": query_type,
        "complexity": complexity,
        "needs_llm": needs_llm,
        "features": features
    }



# --------------------------------------------------
# 3. LLM QUERY PLANNER
# --------------------------------------------------

def llm_query_planner(query, classification):

    if not GROQ_API_KEY or not LLM_MODEL or Groq is None:

        print("LLM unavailable. Using original query.")

        return {
            "action": "original",
            "queries": [query],
            "clarification_needed": False
        }

    try:

        client = Groq(api_key=GROQ_API_KEY)

        prompt = f"""
You are a query planner for an educational NCERT RAG system.

The system answers questions about environmental education,
science, geography, ecology and biodiversity.

Original user query:
{query}

Rule-based classification:
{classification["query_type"]}

Your task:

1. Determine whether the query is ambiguous.
2. Determine whether it needs rewriting, expansion or decomposition.
3. Preserve important scientific terms and exact keywords.
4. Never invent facts or add unsupported assumptions.
5. If the query is too ambiguous to understand, request clarification.
6. Generate at most 3 search queries.

Return ONLY valid JSON in this format:

{{
    "action": "original | rewrite | expand | decompose",
    "queries": [
        "search query 1",
        "search query 2"
    ],
    "clarification_needed": false,
    "clarification_question": ""
}}

Rules:
- Simple queries should use original.
- Ambiguous queries without enough context should request clarification.
- Complex multi-part questions may use decompose.
- Conceptual questions may use expand.
- Preserve exact terms such as jhumming, biodiversity and ecosystem.
"""

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful RAG query planner."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        content = response.choices[0].message.content

        # Extract JSON if the response contains code fences
        content = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            content.strip()
        )

        result = json.loads(content)

        if result.get("clarification_needed"):
            return result

        queries = result.get("queries", [])

        # Validate generated queries
        if not isinstance(queries, list):
            queries = []

        queries = [
            q.strip()
            for q in queries
            if isinstance(q, str) and q.strip()
        ][:3]

        result["queries"] = queries

        return result

    except Exception as error:

        print("LLM planning failed:", error)
        print("Falling back to original query.")

        return {
            "action": "original",
            "queries": [query],
            "clarification_needed": False
        }


# --------------------------------------------------
# 4. TOKENIZATION FOR BM25
# --------------------------------------------------

def tokenize(text):

    return re.findall(
        r"\b[\w'-]+\b",
        text.lower()
    )


# --------------------------------------------------
# 5. DENSE RETRIEVER
# --------------------------------------------------

class DenseRetriever:

    def __init__(self, model, collection):

        self.model = model
        self.collection = collection

    def search(self, query, top_k):

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved = []

        for i, chunk_id in enumerate(results["ids"][0]):

            retrieved.append({
                "id": chunk_id,
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved


# --------------------------------------------------
# 6. BM25 RETRIEVER
# --------------------------------------------------

class BM25Retriever:

    def __init__(self, chunks):

        self.chunks = chunks

        self.tokenized_corpus = [
            tokenize(chunk["page_content"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query, top_k):

        tokens = tokenize(query)

        scores = self.bm25.get_scores(tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:

            chunk = self.chunks[index]

            results.append({
                "id": chunk["metadata"]["chunk_id"],
                "content": chunk["page_content"],
                "metadata": chunk["metadata"],
                "bm25_score": float(scores[index])
            })

        return results


# --------------------------------------------------
# 7. RECIPROCAL RANK FUSION
# --------------------------------------------------

def reciprocal_rank_fusion(ranked_lists):

    fused_scores = defaultdict(float)
    chunk_data = {}

    for ranked_list in ranked_lists:

        for rank, chunk in enumerate(ranked_list, start=1):

            chunk_id = chunk["id"]

            fused_scores[chunk_id] += (
                1 / (RRF_K + rank)
            )

            chunk_data[chunk_id] = chunk

    sorted_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    results = []

    for chunk_id in sorted_ids:

        chunk = chunk_data[chunk_id].copy()

        chunk["rrf_score"] = fused_scores[chunk_id]

        results.append(chunk)

    return results


# --------------------------------------------------
# 8. HYBRID RETRIEVER
# --------------------------------------------------

class HybridRetriever:

    def __init__(self, dense, bm25):

        self.dense = dense
        self.bm25 = bm25

    def search(self, queries):

        ranked_lists = []

        for query in queries:

            dense_results = self.dense.search(
                query,
                DENSE_TOP_K
            )

            bm25_results = self.bm25.search(
                query,
                BM25_TOP_K
            )

            ranked_lists.append(dense_results)
            ranked_lists.append(bm25_results)

        fused_results = reciprocal_rank_fusion(
            ranked_lists
        )

        return fused_results


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

def display_results(results):

    print("\n" + "=" * 65)
    print("FINAL RETRIEVED RESULTS")
    print("=" * 65)

    for rank, chunk in enumerate(
        results[:FINAL_TOP_K],
        start=1
    ):

        metadata = chunk["metadata"]

        print(f"\nRESULT {rank}")
        print("-" * 65)

        print("Chunk ID:", chunk["id"])
        print("Source:", metadata.get("source"))
        print("Class:", metadata.get("class"))
        print("Subject:", metadata.get("subject"))
        print("Chapter:", metadata.get("chapter"))
        print("Pages:", metadata.get("pages"))

        print("RRF score:", round(chunk["rrf_score"], 6))

        print("\nContent:")
        print(chunk["content"])


# --------------------------------------------------
# 10. MAIN
# --------------------------------------------------

def main():

    print("Loading NCERT chunks...")

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=DB_PATH
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Collection count:", collection.count())

    # Initialize retrievers
    dense = DenseRetriever(
        model,
        collection
    )

    bm25 = BM25Retriever(chunks)

    hybrid = HybridRetriever(
        dense,
        bm25
    )

    # User input
    query = input("\nAsk EcoLearn: ")

    # Your existing hybrid retrieval
    retrieved_chunks = hybrid.search([query])

    # Complete the generation pipeline
    result = complete_rag_answer(
        query,
        retrieved_chunks
    )

    print("\n" + "=" * 60)
    print("ECOLEARN ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("SOURCES")
    print("=" * 60)

    for source in result["sources"]:
        print(
            f"[{source['source_id']}] "
            f"{source['source']} | "
            f"{source['chapter']} | "
            f"Pages {source['page_start']}-{source['page_end']}"
        )


if __name__ == "__main__":
    main()
