
import json
import re
import math
import csv

from pathlib import Path
from collections import defaultdict

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ==================================================
# CONFIGURATION
# ==================================================

CHUNKS_PATH = Path("processed/chunks.jsonl")
DATASET_PATH = Path("annotated_dataset.jsonl")

OUTPUT_PATH = Path("retrieval_results.csv")

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "ecolearn_bge_small"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DENSE_TOP_K = 20
BM25_TOP_K = 20
RERANK_TOP_K = 20

K_VALUES = [1, 3, 5, 10]


# ==================================================
# LOAD DATA
# ==================================================

def load_jsonl(path):

    with open(path, "r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


chunks = load_jsonl(CHUNKS_PATH)
dataset = load_jsonl(DATASET_PATH)

chunk_map = {
    chunk["metadata"]["chunk_id"]: chunk
    for chunk in chunks
}

print("Corpus chunks:", len(chunks))
print("Evaluation questions:", len(dataset))


# ==================================================
# INITIALIZE RETRIEVERS
# ==================================================

print("\nLoading BGE model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Building BM25 index...")

def tokenize(text):
    return re.findall(r"\b[\w'-]+\b", text.lower())


bm25 = BM25Okapi([
    tokenize(chunk["page_content"])
    for chunk in chunks
])

print("Loading reranker...")

reranker = CrossEncoder(
    RERANKER_MODEL,
    device="cpu"
)


# ==================================================
# DENSE RETRIEVAL
# ==================================================

def dense_retrieve(query, top_k=20):

    embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    result = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=min(top_k, collection.count())
    )

    return result["ids"][0]


# ==================================================
# BM25 RETRIEVAL
# ==================================================

def bm25_retrieve(query, top_k=20):

    scores = bm25.get_scores(
        tokenize(query)
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for idx in ranked_indices:

        if scores[idx] <= 0:
            break

        results.append(
            chunks[idx]["metadata"]["chunk_id"]
        )

        if len(results) >= top_k:
            break

    return results


# ==================================================
# RECIPROCAL RANK FUSION
# ==================================================

def reciprocal_rank_fusion(
    rankings,
    rrf_k=60,
    top_k=20
):

    scores = defaultdict(float)

    for ranking in rankings:

        for rank, chunk_id in enumerate(
            ranking, start=1
        ):

            scores[chunk_id] += (
                1 / (rrf_k + rank)
            )

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        chunk_id
        for chunk_id, score in ranked[:top_k]
    ]


# ==================================================
# HYBRID RETRIEVAL
# ==================================================

def hybrid_retrieve(query, top_k=20):

    dense_results = dense_retrieve(
        query, DENSE_TOP_K
    )

    bm25_results = bm25_retrieve(
        query, BM25_TOP_K
    )

    return reciprocal_rank_fusion(
        [dense_results, bm25_results],
        top_k=top_k
    )


# ==================================================
# HYBRID + RERANKING
# ==================================================

def hybrid_rerank(query, top_k=20):

    candidates = hybrid_retrieve(
        query,
        top_k=RERANK_TOP_K
    )

    candidate_chunks = [
        chunk_map[cid]
        for cid in candidates
        if cid in chunk_map
    ]

    if not candidate_chunks:
        return []

    pairs = [
        (query, chunk["page_content"])
        for chunk in candidate_chunks
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidate_chunks, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    return [
        chunk["metadata"]["chunk_id"]
        for chunk, score in ranked[:top_k]
    ]


# ==================================================
# EVALUATION METRICS
# ==================================================

def precision_at_k(retrieved, relevant, k):

    if not retrieved[:k]:
        return 0.0

    return sum(
        cid in relevant
        for cid in retrieved[:k]
    ) / k


def recall_at_k(retrieved, relevant, k):

    if not relevant:
        return None

    return sum(
        cid in relevant
        for cid in retrieved[:k]
    ) / len(relevant)


def mrr_at_k(retrieved, relevant, k):

    for rank, cid in enumerate(
        retrieved[:k], start=1
    ):

        if cid in relevant:
            return 1.0 / rank

    return 0.0


def hit_rate_at_k(retrieved, relevant, k):

    return float(
        any(cid in relevant for cid in retrieved[:k])
    )


def ndcg_at_k(retrieved, relevant, k):

    relevance = [
        1 if cid in relevant else 0
        for cid in retrieved[:k]
    ]

    dcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(
            relevance, start=1
        )
    )

    ideal = sorted(relevance, reverse=True)

    idcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(
            ideal, start=1
        )
    )

    return dcg / idcg if idcg else 0.0


# ==================================================
# RETRIEVER CONFIGURATIONS
# ==================================================

RETRIEVERS = {
    "Dense": dense_retrieve,
    "BM25": bm25_retrieve,
    "Hybrid_RRF": hybrid_retrieve,
    "Hybrid_RRF_Rerank": hybrid_rerank,
}


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    all_results = []

    summary = defaultdict(
        lambda: defaultdict(list)
    )

    for q_index, item in enumerate(
        dataset, start=1
    ):

        query = item["query"]

        relevant = set(
            item["relevant_chunk_ids"]
        )

        if not relevant:
            print(
                f"Skipping question without labels: {query}"
            )
            continue

        print(
            f"\nQuestion {q_index}/{len(dataset)}: {query}"
        )

        for retriever_name, retrieve_fn in RETRIEVERS.items():

            retrieved = retrieve_fn(query)

            retrieved = list(
                dict.fromkeys(retrieved)
            )

            for k in K_VALUES:

                metrics = {
                    "Precision": precision_at_k(
                        retrieved, relevant, k
                    ),
                    "Recall": recall_at_k(
                        retrieved, relevant, k
                    ),
                    "MRR": mrr_at_k(
                        retrieved, relevant, k
                    ),
                    "HitRate": hit_rate_at_k(
                        retrieved, relevant, k
                    ),
                    "nDCG": ndcg_at_k(
                        retrieved, relevant, k
                    ),
                }

                for metric_name, score in metrics.items():

                    if score is not None:
                        summary[retriever_name][
                            f"{metric_name}@{k}"
                        ].append(score)

            all_results.append({
                "query": query,
                "query_type": item.get("query_type", ""),
                "retriever": retriever_name,
                "retrieved_ids": retrieved,
                "relevant_ids": list(relevant),
            })

            print(
                f"  {retriever_name}: "
                f"Retrieved {len(retrieved)} chunks"
            )

    # ----------------------------------------------
    # PRINT SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 75)

    metric_names = [
        "Precision@5",
        "Recall@5",
        "MRR@5",
        "HitRate@5",
        "nDCG@5",
    ]

    print(
        f"{'Retriever':<25}"
        + "".join(f"{m:<15}" for m in metric_names)
    )

    for retriever_name, metrics in summary.items():

        values = []

        for metric in metric_names:

            scores = metrics[metric]

            average = (
                sum(scores) / len(scores)
                if scores else 0.0
            )

            values.append(f"{average:.4f}")

        print(
            f"{retriever_name:<25}"
            + "".join(f"{v:<15}" for v in values)
        )

    # ----------------------------------------------
    # SAVE DETAILED RESULTS
    # ----------------------------------------------

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "query",
            "query_type",
            "retriever",
            "retrieved_ids",
            "relevant_ids"
        ])

        for result in all_results:

            writer.writerow([
                result["query"],
                result["query_type"],
                result["retriever"],
                "|".join(result["retrieved_ids"]),
                "|".join(result["relevant_ids"])
            ])

    print("\nDetailed results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
