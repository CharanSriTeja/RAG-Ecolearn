
import json
import re
from pathlib import Path
from collections import Counter

INPUT_FILE = Path("processed/cleaned_pages.jsonl")
OUTPUT_DIR = Path("processed")
OUTPUT_FILE = OUTPUT_DIR / "enriched_pages.jsonl"


def extract_document_metadata(source: str) -> dict:
    """
    Extract class and chapter information from filenames.

    Example:
    class_10_Agriculture.pdf
    """

    filename = Path(source).name
    stem = Path(filename).stem

    pattern = r"^class_(\d+)_(.+)$"
    match = re.match(pattern, stem, re.IGNORECASE)

    if not match:
        raise ValueError(
            f"Filename does not follow expected format: {filename}"
        )

    class_number = int(match.group(1))
    chapter_title = match.group(2).strip()

    # Generate a consistent document identifier.
    document_id = re.sub(
        r"[^a-z0-9]+",
        "_",
        stem.lower()
    ).strip("_")

    return {
        "document_id": document_id,
        "class": class_number,
        "chapter": chapter_title,
        "subject": "unknown",
        "textbook": "NCERT"
    }


def enrich_metadata():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    document_cache = {}
    class_counts = Counter()
    total_pages = 0

    with INPUT_FILE.open("r", encoding="utf-8") as infile, \
         OUTPUT_FILE.open("w", encoding="utf-8") as outfile:

        for line in infile:
            if not line.strip():
                continue

            record = json.loads(line)

            metadata = record["metadata"]
            source = metadata["source"]

            # Extract document metadata only once per PDF.
            if source not in document_cache:
                document_cache[source] = extract_document_metadata(source)

            document_metadata = document_cache[source]

            # Add document-level information to page metadata.
            metadata.update(document_metadata)

            record["metadata"] = metadata

            outfile.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            class_counts[document_metadata["class"]] += 1
            total_pages += 1

    print("Metadata enrichment completed!")
    print(f"Total pages processed: {total_pages}")
    print(f"Unique PDF documents: {len(document_cache)}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nPages per class:")
    for class_number, count in sorted(class_counts.items()):
        print(f"Class {class_number}: {count} pages")


if __name__ == "__main__":
    enrich_metadata()
