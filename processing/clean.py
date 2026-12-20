
import json
import re
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "extracted" / "pages.jsonl"

OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "cleaned_pages.jsonl"


# Keep False until repeated lines are manually verified.
REMOVE_REPEATED_BOUNDARY_LINES = False


def normalize_text(text):

    # Normalize Unicode representation
    text = unicodedata.normalize("NFC", text)

    # Replace unusual spaces
    text = text.replace("\u00a0", " ")
    text = text.replace("\u200b", "")

    # Remove soft hyphens
    text = text.replace("\u00ad", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unwanted control characters
    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char)[0] != "C"
    )

    lines = []

    for line in text.split("\n"):

        # Remove trailing and leading spaces
        line = line.strip()

        # Normalize repeated spaces and tabs
        line = re.sub(r"[ \t]+", " ", line)

        lines.append(line)

    # Limit excessive blank lines
    text = "\n".join(lines)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def find_repeated_boundary_lines(documents):

    boundary_counts = defaultdict(Counter)
    source_pages = defaultdict(int)

    for doc in documents:

        source = doc["metadata"]["source"]

        lines = [
            line.strip()
            for line in doc["page_content"].splitlines()
            if line.strip()
        ]

        source_pages[source] += 1

        # Consider only first and last three non-empty lines
        boundary_lines = set(lines[:3] + lines[-3:])

        for line in boundary_lines:

            # Ignore long content lines
            if len(line) <= 100:
                boundary_counts[source][line] += 1

    repeated = defaultdict(set)

    for source, counter in boundary_counts.items():

        total_pages = source_pages[source]

        threshold = max(3, int(total_pages * 0.6))

        for line, count in counter.items():

            if count >= threshold:
                repeated[source].add(line)

    return repeated


def remove_verified_boundary_lines(text, repeated_lines):

    lines = text.splitlines()

    # Find first and last non-empty line positions
    non_empty = [
        i for i, line in enumerate(lines)
        if line.strip()
    ]

    if not non_empty:
        return text

    boundary_positions = set(
        non_empty[:3] + non_empty[-3:]
    )

    cleaned = []

    for index, line in enumerate(lines):

        if (
            index in boundary_positions
            and line.strip() in repeated_lines
        ):
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def main():

    documents = []

    with open(INPUT_FILE, "r", encoding="utf-8") as f:

        for line in f:
            if line.strip():
                documents.append(json.loads(line))

    print("Total pages loaded:", len(documents))

    # Detect possible repetitive headers and footers
    repeated_lines = find_repeated_boundary_lines(documents)

    print("\nPossible repeated headers/footers:")

    for source, lines in repeated_lines.items():

        print(f"\n{source}")

        for line in sorted(lines):
            print(" -", line)

    cleaned_count = 0
    removed_count = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

        for doc in documents:

            original_text = doc["page_content"]

            cleaned_text = normalize_text(original_text)

            source = doc["metadata"]["source"]

            if REMOVE_REPEATED_BOUNDARY_LINES:

                before = len(cleaned_text)

                cleaned_text = remove_verified_boundary_lines(
                    cleaned_text,
                    repeated_lines.get(source, set())
                )

                if len(cleaned_text) < before:
                    removed_count += 1

            doc["page_content"] = cleaned_text

            doc["metadata"]["cleaning"] = "normalized"

            f.write(
                json.dumps(doc, ensure_ascii=False) + "\n"
            )

            cleaned_count += 1

    print("\n========== CLEANING COMPLETE ==========")
    print("Pages processed:", cleaned_count)
    print("Pages with boundary removal:", removed_count)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
