
import json
import pymupdf4llm

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "raw"

OUTPUT_DIR = BASE_DIR / "extracted"

MARKDOWN_DIR = OUTPUT_DIR / "markdown"

MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf(pdf_path):

    print(f"\nProcessing: {pdf_path.name}")

    # Extract PDF page-wise as Markdown
    pages = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True
    )

    all_text = []
    total_chars = 0
    low_text_pages = []

    markdown_path = MARKDOWN_DIR / f"{pdf_path.stem}.md"

    with open(markdown_path, "w", encoding="utf-8") as md_file:

        for page_number, page in enumerate(pages, start=1):

            text = page["text"].strip()

            total_chars += len(text)

            if len(text) < 100:
                low_text_pages.append(page_number)

            # Preserve page separation
            md_file.write(
                f"\n\n<!-- PAGE {page_number} -->\n\n"
            )

            md_file.write(text)

            all_text.append({
                "page_content": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number,
                    "total_pages": len(pages),
                    "extraction_method": "pymupdf4llm",
                    "format": "markdown"
                }
            })

    print(f"Pages: {len(pages)}")
    print(f"Characters: {total_chars}")
    print(f"Low-text pages: {low_text_pages}")
    print(f"Saved: {markdown_path}")

    return all_text


def main():

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDFs found!")
        return

    jsonl_path = OUTPUT_DIR / "pages.jsonl"

    total_pages = 0

    with open(jsonl_path, "w", encoding="utf-8") as jsonl_file:

        for pdf_path in pdf_files:

            documents = extract_pdf(pdf_path)

            for document in documents:

                jsonl_file.write(
                    json.dumps(document, ensure_ascii=False) + "\n"
                )

            total_pages += len(documents)

    print("\n========== EXTRACTION COMPLETE ==========")
    print(f"PDF files: {len(pdf_files)}")
    print(f"Total pages: {total_pages}")
    print(f"JSONL: {jsonl_path}")


if __name__ == "__main__":
    main()
