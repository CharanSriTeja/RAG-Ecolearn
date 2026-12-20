
import json
import re

from pathlib import Path
from sentence_transformers import CrossEncoder
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# Configuration
CHUNKS_PATH = Path("processed/chunks.jsonl")
DATASET_PATH = Path("eval_dataset.jsonl")
OUTPUT_PATH = Path("annotated_dataset.jsonl")

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "ecolearn_bge_small"

DENSE_TOP_K = 30
BM25_TOP_K = 30
FINAL_TOP_K = 15

# This is a heuristic threshold, not a calibrated probability.
RELEVANCE_THRESHOLD = 0.0


# Load chunks and questions
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


chunks = load_jsonl(CHUNKS_PATH)
questions = load_jsonl(DATASET_PATH)

chunk_map = {
    c["metadata"]["chunk_id"]: c
    for c in chunks
}

# Initialize models
print("Loading BGE...")
embedding_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

print("Loading ChromaDB...")
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection(COLLECTION_NAME)

print("Loading BM25...")
def tokenize(text):
    return re.findall(r"\b[\w'-]+\b", text.lower())

bm25 = BM25Okapi([
    tokenize(c["page_content"])
    for c in chunks
])

print("Loading cross-encoder...")
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)


# Dense retrieval
def dense_retrieve(query):
    embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    result = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=min(DENSE_TOP_K, collection.count())
    )

    return result["ids"][0]


# BM25 retrieval
def bm25_retrieve(query):
    scores = bm25.get_scores(tokenize(query))

    indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for idx in indices:
        if scores[idx] <= 0:
            break

        results.append(
            chunks[idx]["metadata"]["chunk_id"]
        )

        if len(results) >= BM25_TOP_K:
            break

    return results


# Candidate retrieval
def retrieve_candidates(query):
    dense_ids = dense_retrieve(query)
    bm25_ids = bm25_retrieve(query)

    candidate_ids = list(
        dict.fromkeys(dense_ids + bm25_ids)
    )

    return [
        chunk_map[cid]
        for cid in candidate_ids
        if cid in chunk_map
    ]


# Local relevance scoring
def annotate_question(query, candidates):
    if not candidates:
        return []

    pairs = [
        (query, chunk["page_content"])
        for chunk in candidates
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    # Keep the top candidates above the heuristic threshold.
    relevant_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk, score in ranked[:FINAL_TOP_K]
        if float(score) >= RELEVANCE_THRESHOLD
    ]

    return relevant_ids


# Main
def main():

    output = []

    for i, item in enumerate(questions, start=1):
        query = item["query"]

        print(f"\n[{i}/{len(questions)}] {query}")

        candidates = retrieve_candidates(query)

        relevant_ids = annotate_question(
            query,
            candidates
        )

        record = {
            **item,
            "relevant_chunk_ids": relevant_ids,
            "annotation_method": "BGE + BM25 + local cross-encoder",
        }

        output.append(record)

        print("Candidates:", len(candidates))
        print("Selected:", len(relevant_ids))

        # Save progress after each question
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            for row in output:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\nAnnotation completed:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
