
import json
import re
from pathlib import Path
from collections import defaultdict

INPUT_FILE = Path("processed/final_pages.jsonl")
OUTPUT_FILE = Path("processed/chunks.jsonl")

CHUNK_SIZE = 1200
MAX_CHUNK_SIZE = 1500


def load_pages():
    """Load page records and group them by their source PDF."""
    documents = defaultdict(list)

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            metadata = record["metadata"]

            document_id = metadata.get("document_id", metadata["source"])
            documents[document_id].append(record)

    for pages in documents.values():
        pages.sort(key=lambda item: item["metadata"]["page"])

    return documents


# def update_heading_path(line, heading_path):
#     """Update the Markdown heading hierarchy."""
#     match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)

#     if not match:
#         return None

#     level = len(match.group(1))
#     heading = match.group(2).strip()

#     # Remove headings at the same or deeper level.
#     heading_path[:] = heading_path[:level - 1]
#     heading_path.append(heading)

#     return heading

def update_heading_path(line, heading_path):
    """Detect genuine Markdown section headings."""

    match = re.match(
        r"^(#{1,6})\s+(.+?)\s*#*\s*$",
        line
    )

    if not match:
        return None

    level = len(match.group(1))
    heading = match.group(2).strip()

    # Do not treat questions as section headings.
    if "?" in heading:
        return None

    # Remove headings at the same or deeper level.
    heading_path[:] = heading_path[:level - 1]

    heading_path.append(heading)

    return heading


def split_long_text(text, max_size):
    """Split an oversized block at sentence boundaries where possible."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    pieces = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_size:
            if current:
                pieces.append(current)
                current = ""

            # Hard-split only when an individual sentence is too long.
            for start in range(0, len(sentence), max_size):
                pieces.append(sentence[start:start + max_size])

            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)

    return pieces


def extract_blocks(pages):
    """
    Convert page Markdown into content blocks while tracking
    the current heading hierarchy and original page number.
    """
    blocks = []
    heading_path = []

    for record in pages:
        page_text = record["page_content"]
        page_number = record["metadata"]["page"]

        lines = page_text.splitlines()
        current_lines = []

        def save_block():
            if not current_lines:
                return

            text = "\n".join(current_lines).strip()

            if text:
                blocks.append({
                    "text": text,
                    "page": page_number,
                    "heading_path": heading_path.copy()
                })

            current_lines.clear()

        i = 0

        while i < len(lines):
            line = lines[i].strip()

            if not line:
                save_block()
                i += 1
                continue

            if re.match(r"^#{1,6}\s+", line):
                save_block()
                update_heading_path(line, heading_path)
                i += 1
                continue

            current_lines.append(lines[i])
            i += 1

        save_block()

    return blocks


def create_chunks(blocks, document_metadata):
    """Pack related blocks into chunks without exceeding the target."""
    chunks = []

    current_text = ""
    current_pages = set()
    current_headings = []

    def save_chunk():
        nonlocal current_text, current_pages, current_headings

        if not current_text.strip():
            return

        chunks.append({
            "page_content": current_text.strip(),
            "metadata": {
                **document_metadata,
                "page_start": min(current_pages),
                "page_end": max(current_pages),
                "pages": sorted(current_pages),
                "heading_paths": current_headings.copy()
            }
        })

        current_text = ""
        current_pages = set()
        current_headings = []

    for block in blocks:
        heading = " > ".join(block["heading_path"])

        # Add heading context to the block.
        block_text = block["text"]

        if heading:
            block_text = f"[Section: {heading}]\n{block_text}"

        # Split blocks that are larger than the maximum size.
        if len(block_text) > MAX_CHUNK_SIZE:
            save_chunk()

            pieces = split_long_text(block_text, CHUNK_SIZE)

            for piece in pieces:
                current_text = piece
                current_pages = {block["page"]}
                current_headings = [heading] if heading else []
                save_chunk()

            continue

        separator = "\n\n" if current_text else ""
        candidate = current_text + separator + block_text

        if current_text and len(candidate) > CHUNK_SIZE:
            save_chunk()
            candidate = block_text

        current_text = candidate
        current_pages.add(block["page"])

        if heading and heading not in current_headings:
            current_headings.append(heading)

    save_chunk()

    return chunks


def main():
    documents = load_pages()

    total_chunks = 0
    all_chunk_lengths = []

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        for document_id, pages in documents.items():

            # Metadata is common to all pages in this PDF.
            document_metadata = {
                key: value
                for key, value in pages[0]["metadata"].items()
                if key not in {"page", "total_pages", "cleaning",
                               "extraction_method", "format"}
            }

            blocks = extract_blocks(pages)
            chunks = create_chunks(blocks, document_metadata)

            for index, chunk in enumerate(chunks, start=1):
                chunk["metadata"]["chunk_id"] = (
                    f"{document_id}_chunk_{index:04d}"
                )
                chunk["metadata"]["chunk_index"] = index

                output.write(
                    json.dumps(chunk, ensure_ascii=False) + "\n"
                )

                length = len(chunk["page_content"])
                all_chunk_lengths.append(length)
                total_chunks += 1

    print("\nChunking completed!")
    print(f"Documents processed: {len(documents)}")
    print(f"Total chunks: {total_chunks}")

    if all_chunk_lengths:
        print(f"Average chunk size: "
              f"{sum(all_chunk_lengths) / len(all_chunk_lengths):.0f}")
        print(f"Smallest chunk: {min(all_chunk_lengths)}")
        print(f"Largest chunk: {max(all_chunk_lengths)}")

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
