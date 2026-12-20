
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# Configuration
INPUT_FILE = Path("processed/chunks.jsonl")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "ecolearn_bge_small"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 32


def load_chunks():
    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def prepare_metadata(chunk):
    metadata = {}

    for key, value in chunk.items():
        if key in {"chunk_id", "content", "text"}:
            continue

        if isinstance(value, (str, int, float, bool)):
            metadata[key] = value

        elif isinstance(value, (list, dict)):
            metadata[key] = json.dumps(value, ensure_ascii=False)

    return metadata


def main():
    print("Loading chunks...")
    chunks = load_chunks()

    print(f"Total chunks: {len(chunks)}")

    print("\nLoading embedding model...")
    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Model loaded.")

    print("\nConnecting to ChromaDB...")
    client = chromadb.PersistentClient(path=DB_PATH)

    # Create a separate collection for this model.
    # Delete only this collection if it already exists.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("\nGenerating and storing embeddings...")

    for start in tqdm(range(0, len(chunks), BATCH_SIZE)):
        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            chunk["page_content"]
            for chunk in batch
        ]

        ids = [
            chunk["metadata"]["chunk_id"]
            for chunk in batch
        ]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        metadatas = [
            prepare_metadata(chunk["metadata"])
            for chunk in batch
        ]
        
        collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

    print("\nEmbedding pipeline completed!")
    print("Collection:", COLLECTION_NAME)
    print("Stored chunks:", collection.count())
    print("Embedding dimensions:", model.get_sentence_embedding_dimension())


if __name__ == "__main__":
    main()
