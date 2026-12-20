# EcoLearn-RAG — Step-by-Step Guide to Building the RAG Pipeline

This document walks through how to build, validate, index, query, and evaluate the **EcoLearn NCERT Retrieval-Augmented Generation (RAG)** project using the files in `EcoLearn-RAG/`.

---

## Architecture Overview

```text
raw/*.pdf (21 PDFs)
  │
  ▼  1. extract.py (+ test_pymupdf4llm.py / inspect_source.py / check_extraction.py)
extracted/pages.jsonl (307 pages) + extracted/markdown/*.md
  │
  ▼  2. clean.py (+ validate_cleaning.py)
processed/cleaned_pages.jsonl
  │
  ▼  3. enrich_metadata.py
processed/enriched_pages.jsonl
  │
  ▼  4. assign_subjects.py
processed/final_pages.jsonl
  │
  ▼  5. chunk.py (+ inspect_ch.py)
processed/chunks.jsonl (933 chunks)
  │
  ▼  6. create_embed.py
chroma_db/ (collection: ecolearn_bge_small, BAAI/bge-small-en-v1.5)
  │
  ├──► 7. Query & Answer: retrieve.py + generation.py
  │       (Dense + BM25 + RRF → Cross-Encoder Rerank → Groq LLM with [S1]..[S5] citations)
  │
  └──► 8. Evaluate Retrieval: auto_annotate.py → evaluation_retrieval.py
          (eval_dataset.jsonl → annotated_dataset.jsonl → retrieval_results.csv)
```

---

## Step 0: Environment & Dependencies

### 1. Python Virtual Environment
Run all commands from inside `EcoLearn-RAG/`:

```powershell
cd EcoLearn-RAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Packages
Install the packages listed in `requirements.txt` along with the pipeline dependencies imported directly by the scripts (`pymupdf4llm`, `chromadb`, `rank-bm25`, `groq`, `tqdm`):

```powershell
pip install -r requirements.txt
pip install pymupdf4llm chromadb rank-bm25 groq tqdm
```

### 3. Configure `.env`
Create `.env` in `EcoLearn-RAG/` with your Groq credentials (used by `retrieve.py` and `generation.py`):

```env
GROQ_API_KEY=your_groq_api_key
LLM_MODEL=llama-3.3-70b-versatile
```

> **Note:** Both `retrieve.py` and `generation.py` read `os.getenv("GROQ_API_KEY")` and `os.getenv("LLM_MODEL")` via `python-dotenv`. (If `LLM_MODEL` is missing, `generation.py` raises an error on startup.)

---

## Step 1: Prepare Raw NCERT PDFs (`raw/`)

Place source textbook chapter PDFs inside `raw/` following the naming convention enforced by `enrich_metadata.py`:

```text
class_<NUMBER>_<Chapter Title>.pdf
```

Example files in `raw/` (21 PDFs plus `class_5_Our Wondrous World.zip` archive):
- `raw/class_6_Nature’s Treasures.pdf`
- `raw/class_8_Land, Soil, Water,Natural Vegetation and wildlife resources.pdf`
- `raw/class_10_Agriculture.pdf`
- `raw/class_12_Ecosystem.pdf`

---

## Step 2: Test & Run PDF Extraction

### Optional: Single-PDF Extraction Test
- **`test_pymupdf4llm.py`**: Extracts `raw/class_10_Agriculture.pdf` page-by-page using `pymupdf4llm.to_markdown(..., page_chunks=True)`, writes `extracted/comparison/agriculture.md`, and prints page 1 for visual verification.
- **`inspect_source.py`**: Prints the first 7,000 characters of `extracted/markdown/class_10_Agriculture.md` to verify heading/table formatting.

```powershell
python test_pymupdf4llm.py
python inspect_source.py
```

### Full Extraction (`extract.py`)
- Reads every `*.pdf` in `raw/` (sorted).
- Extracts each page as Markdown with `pymupdf4llm.to_markdown(..., page_chunks=True)`.
- Writes per-book Markdown files to `extracted/markdown/<stem>.md` (with `<!-- PAGE N -->` markers).
- Writes page-level JSON records to `extracted/pages.jsonl` (307 pages across 21 PDFs) with `page_content` and `metadata` (`source`, `page`, `total_pages`, `extraction_method`, `format`).

```powershell
python extract.py
```

### Validate Extraction (`check_extraction.py`)
Reads `extracted/pages.jsonl`, reports total pages, flags pages with `< 100` characters, and prints a sample page (`> 500` chars):

```powershell
python check_extraction.py
```

---

## Step 3: Clean & Normalize Extracted Pages

### Run Cleaning (`clean.py`)
- Reads `extracted/pages.jsonl`.
- `normalize_text()` applies Unicode `NFC` normalization, replaces `\u00a0` with spaces, removes `\u200b` and `\u00ad`, normalizes line endings (`\r\n` → `\n`), strips control characters, collapses repeated spaces/tabs, and limits consecutive blank lines to `\n\n`.
- `find_repeated_boundary_lines()` inspects the first 3 and last 3 lines per page and prints candidate headers/footers appearing in `>= 60%` of a PDF's pages (at least 3).
- By default `REMOVE_REPEATED_BOUNDARY_LINES = False` so boundary lines are only stripped after manual verification.
- Outputs `processed/cleaned_pages.jsonl`.

```powershell
python clean.py
```

### Validate Cleaning (`validate_cleaning.py`)
Counts total pages, empty pages, and total characters in `processed/cleaned_pages.jsonl`, and prints the first record:

```powershell
python validate_cleaning.py
```

---

## Step 4: Enrich Document Metadata & Assign Subjects

### 1. Parse Class, Chapter & Document ID (`enrich_metadata.py`)
- Reads `processed/cleaned_pages.jsonl`.
- `extract_document_metadata()` parses `^class_(\d+)_(.+)$` from each PDF filename and adds:
  - `document_id` (snake_case identifier, e.g. `class_10_agriculture`)
  - `class` (integer grade)
  - `chapter` (title string)
  - `subject` (`"unknown"` placeholder)
  - `textbook` (`"NCERT"`)
- Writes `processed/enriched_pages.jsonl` and prints page counts per class.

```powershell
python enrich_metadata.py
```

### 2. Map Subjects (`assign_subjects.py`)
- Reads `processed/enriched_pages.jsonl`.
- Looks up each `metadata["source"]` in `SUBJECT_MAPPING` (`Geography`, `Science`, `Biology`) and warns if any PDF lacks a mapping.
- Writes `processed/final_pages.jsonl`.

```powershell
python assign_subjects.py
```

---

## Step 5: Structure-Aware Chunking

### Run Chunking (`chunk.py`)
- Reads `processed/final_pages.jsonl` and groups pages by `document_id` sorted by `page`.
- `extract_blocks()` walks Markdown lines, maintains a hierarchical `heading_path` (`#`–`######`, ignoring headings containing `?`), and splits paragraphs into blocks tagged with their `page` and `heading_path`.
- `create_chunks()` prefixes each block with `[Section: <heading_path>]` and packs blocks up to `CHUNK_SIZE = 1200` characters (`MAX_CHUNK_SIZE = 1500`; oversized blocks split at sentence boundaries via `split_long_text()`).
- Assigns deterministic IDs (`<document_id>_chunk_<0001>`), `chunk_index`, `page_start`, `page_end`, `pages`, and `heading_paths`.
- Outputs `processed/chunks.jsonl` (933 chunks).

```powershell
python chunk.py
```

### Inspect Chunks (`inspect_ch.py`)
Prints total chunk count and full metadata + content for the first 3 chunks in `processed/chunks.jsonl`:

```powershell
python inspect_ch.py
```

---

## Step 6: Generate Embeddings & Build ChromaDB Index (`create_embed.py`)

- Reads `processed/chunks.jsonl`.
- Loads `BAAI/bge-small-en-v1.5` via `SentenceTransformer` on CPU.
- Connects to persistent ChromaDB at `./chroma_db` (`chromadb.PersistentClient`), recreates collection `ecolearn_bge_small` with cosine similarity (`{"hnsw:space": "cosine"}`).
- Encodes chunks in batches of `BATCH_SIZE = 32` with `normalize_embeddings=True`, serializes list/dict metadata fields as JSON strings via `prepare_metadata()`, and stores all chunks in ChromaDB.

```powershell
python create_embed.py
```

---

## Step 7: Run Hybrid Retrieval & Grounded Answer Generation

### How `retrieve.py` and `generation.py` Work Together
1. **`retrieve.py`** loads `processed/chunks.jsonl`, `BAAI/bge-small-en-v1.5`, and ChromaDB (`./chroma_db`, collection `ecolearn_bge_small`), and builds:
   - `DenseRetriever` (`DENSE_TOP_K = 10` cosine search)
   - `BM25Retriever` (`BM25Okapi` lexical search, `BM25_TOP_K = 10`)
   - `HybridRetriever` combining both rankings with Reciprocal Rank Fusion (`RRF_K = 60`).
   - *(Also includes `classify_query()` and `llm_query_planner()` helpers for rule-based query classification and Groq query rewriting/decomposition up to 3 sub-queries.)*
2. **`generation.py`** exposes `complete_rag_answer(query, retrieved_chunks)`:
   - **`rerank_chunks()`**: Reranks retrieved candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU) and keeps `top_n = 5`.
   - **`build_context()`**: Formats `[S1]`..`[S5]` source blocks (`source | chapter | Page(s)`) up to `max_context_chars = 14000`.
   - **`generate_answer()`**: Calls Groq (`LLM_MODEL`, `temperature=0.2`, `max_tokens=1200`) with a student-friendly system prompt requiring exact `[S#]` citations and no invented facts.

### Run Interactive Query CLI
```powershell
python retrieve.py
```
Enter a question at `Ask EcoLearn: ` to view the generated answer and cited sources.

---

## Step 8: Annotate & Evaluate Retrieval Quality

### Supporting Data Files
- `questions.csv`: Curated benchmark questions with `expected_phrase`, `expected_keywords`, `band` (`explorer`/`achiever`), and `source_hint`.
- `eval_dataset.jsonl`: 30 JSONL evaluation queries (`query`, `query_type`, `relevant_chunk_ids: []`).

### 1. Auto-Annotate Ground-Truth Candidates (`auto_annotate.py`)
- For each query in `eval_dataset.jsonl`, retrieves `DENSE_TOP_K = 30` (BGE) + `BM25_TOP_K = 30` candidates.
- Scores `(query, chunk)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2`, keeps up to `FINAL_TOP_K = 15` chunks with score `>= 0.0` (`RELEVANCE_THRESHOLD`), and writes `annotated_dataset.jsonl`.

```powershell
python auto_annotate.py
```

### 2. Benchmark Retrievers (`evaluation_retrieval.py`)
- Evaluates 4 retrieval configurations against `annotated_dataset.jsonl`:
  1. `Dense`
  2. `BM25`
  3. `Hybrid_RRF`
  4. `Hybrid_RRF_Rerank`
- Computes `Precision@K`, `Recall@K`, `MRR@K`, `HitRate@K`, and `nDCG@K` for `K in [1, 3, 5, 10]`, prints the `@5` summary table, and exports per-query results to `retrieval_results.csv`.

```powershell
python evaluation_retrieval.py
```

---

## Quick Reference: Complete File Inventory

| File | Role in Pipeline | Input | Output |
|---|---|---|---|
| `requirements.txt` | Core Python dependencies | — | `.venv/` |
| `test_pymupdf4llm.py` | Single-PDF Markdown test | `raw/class_10_Agriculture.pdf` | `extracted/comparison/agriculture.md` |
| `inspect_source.py` | Inspect extracted Markdown | `extracted/markdown/class_10_Agriculture.md` | Console preview |
| `extract.py` | Batch PDF-to-Markdown & JSONL extraction | `raw/*.pdf` | `extracted/markdown/*.md`, `extracted/pages.jsonl` |
| `check_extraction.py` | Flag low-text pages (`< 100` chars) | `extracted/pages.jsonl` | Console report |
| `clean.py` | Unicode normalization & boundary line check | `extracted/pages.jsonl` | `processed/cleaned_pages.jsonl` |
| `validate_cleaning.py` | Check empty pages & character totals | `processed/cleaned_pages.jsonl` | Console report |
| `enrich_metadata.py` | Parse `class`, `chapter`, `document_id` | `processed/cleaned_pages.jsonl` | `processed/enriched_pages.jsonl` |
| `assign_subjects.py` | Assign `subject` from `SUBJECT_MAPPING` | `processed/enriched_pages.jsonl` | `processed/final_pages.jsonl` |
| `chunk.py` | Section-aware Markdown chunking (`1200` chars) | `processed/final_pages.jsonl` | `processed/chunks.jsonl` |
| `inspect_ch.py` | Preview first 3 chunks & metadata | `processed/chunks.jsonl` | Console preview |
| `create_embed.py` | Embed chunks & populate ChromaDB | `processed/chunks.jsonl` | `chroma_db/` (`ecolearn_bge_small`) |
| `retrieve.py` | Interactive hybrid search + RAG CLI | `processed/chunks.jsonl`, `chroma_db/` | Answer + cited sources |
| `generation.py` | Cross-encoder rerank + Groq answer module | Retrieved chunks | Cited answer dict |
| `eval_dataset.jsonl` | 30 evaluation questions | — | Input to `auto_annotate.py` |
| `questions.csv` | Band-tagged evaluation phrases & hints | — | Reference test set |
| `auto_annotate.py` | Generate pseudo-relevance chunk labels | `eval_dataset.jsonl`, `chunks.jsonl`, `chroma_db/` | `annotated_dataset.jsonl` |
| `evaluation_retrieval.py` | Benchmark Dense, BM25, RRF, Rerank | `annotated_dataset.jsonl`, `chunks.jsonl`, `chroma_db/` | `retrieval_results.csv` |

---

## Integration Note (Web Backend)
`web-garage-server/controllers/chatController.js` is configured to forward student chat requests to an HTTP RAG endpoint (`RAG_SERVICE_URL`, default `http://127.0.0.1:8000/ask`) using `fastapi` and `uvicorn` (listed in `requirements.txt` for a future `server.py` wrapper around `retrieve.py` and `generation.py`).
