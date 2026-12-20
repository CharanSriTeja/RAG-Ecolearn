#!/usr/bin/env python3
"""
Extract figures (diagrams, photos) from the PDFs listed in registry.csv.

Why: text extraction never sees pictures. NCERT figures are either embedded
raster images or vector drawings, so this script
  1. finds visual regions on each page (raster images + clusters of vector
     drawings; text boxes, rules and page borders are ignored),
  2. finds captions ('Figure 13.1 ...') and pairs each with the nearest region,
  3. renders each region to a PNG,
  4. writes figures/figures.jsonl (id, label, caption, page, bbox, path ...),
  5. optionally adds figure_ids to your chunks so the chatbot / study cards can
     show the right image next to the right text.

Usage:
  python extract_figures.py --pdf-dir ./raw --out-dir figures          (no registry needed)
  python extract_figures.py --registry registry.csv --pdf-dir ./raw --out-dir figures
  python extract_figures.py ... --only class10-our-environment --dpi 150
      (--only accepts the id, or the PDF file name without .pdf, e.g. "class_10_Our Environment")
  python extract_figures.py ... --link-chunks chunks/B.jsonl --linked-out chunks/B_fig.jsonl
  python extract_figures.py ... --keep-unlabelled      # also save regions with no caption

Copyright: textbook figures are copyrighted. Use these for development and for
choosing which figures matter; before a public release redraw them (simple SVG),
use openly licensed images with credit, or get permission.
"""
import argparse
import csv
import json
import re
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz

CAPTION_RE = re.compile(r"^\s*(?:figure|fig\.)\s*(\d+(?:\.\d+)*)", re.I)
MIN_W, MIN_H = 50, 40            # points; smaller regions are icons/bullets
MAX_CAPTION_DISTANCE = 150       # points between caption and its region


def grow(r, g):
    return fitz.Rect(r.x0 - g, r.y0 - g, r.x1 + g, r.y1 + g)


def cluster(rects, gap):
    """Merge rectangles that touch or are within `gap` points of each other."""
    clusters = []
    for r in rects:
        r = fitz.Rect(r)
        hit = [c for c in clusters if grow(c, gap).intersects(r)]
        for c in hit:
            clusters.remove(c)
            r |= c
        clusters.append(r)
    return clusters


def gap_between(a, b):
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0)
    return (dx * dx + dy * dy) ** 0.5


def page_regions(page):
    """Return [(rect, kind)] for visual regions on a page."""
    page_rect, area = page.rect, page.rect.width * page.rect.height
    raster = []
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"])
        if r.width * r.height > 0.7 * area:       # scanned full page, not a figure
            continue
        if r.width >= MIN_W and r.height >= MIN_H:
            raster.append(r)

    vector = []
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        w, h = r.width, r.height
        if w * h > 0.6 * area:                      # page border / background
            continue
        if max(w, h) > 0.6 * page_rect.width and min(w, h) < 3:   # long rule
            continue
        if r.y1 < 0.06 * page_rect.height or r.y0 > 0.94 * page_rect.height:
            continue                                # header / footer decoration
        # lines have zero height/width and never 'intersect' in PyMuPDF: make them non-empty
        vector.append(fitz.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5))

    regions = []
    for r in cluster(raster + vector, gap=6):
        if r.width < MIN_W or r.height < MIN_H:
            continue
        has_raster = any(r.intersects(x) for x in raster)
        text_len = len(page.get_text("text", clip=r).strip())
        if not has_raster and text_len > 150:       # a text box, not a diagram
            continue
        has_vector = any(r.intersects(v) for v in vector)
        kind = "mixed" if has_raster and has_vector else ("raster" if has_raster else "vector")
        regions.append((r & page_rect, kind))
    return regions


def page_captions(page):
    blocks = sorted(page.get_text("blocks"), key=lambda b: (b[1], b[0]))
    caps = []
    for i, b in enumerate(blocks):
        if b[6] != 0:
            continue
        text = re.sub(r"\s+", " ", b[4]).strip()
        m = CAPTION_RE.match(text)
        if not m:
            continue
        rect = fitz.Rect(b[:4])
        if len(text) <= 14 and i + 1 < len(blocks):      # 'Figure 13.1' alone
            nxt = blocks[i + 1]
            if nxt[6] == 0 and nxt[1] - b[3] < 40:
                text += " " + re.sub(r"\s+", " ", nxt[4]).strip()
                rect |= fitz.Rect(nxt[:4])
        caps.append({"label": m.group(1), "text": text, "rect": rect})
    return caps


def process_pdf(row, pdf_dir, out_dir, dpi, keep_unlabelled, max_pages):
    figures, warnings = [], []
    img_dir = out_dir / row["id"]
    with fitz.open(pdf_dir / row["file"]) as doc:
        for pno, page in enumerate(doc, 1):
            if max_pages and pno > max_pages:
                break
            regions, caps = page_regions(page), page_captions(page)
            pairs, used = [], set()
            for cap in caps:
                best, best_d = None, MAX_CAPTION_DISTANCE
                for idx, (r, kind) in enumerate(regions):
                    d = gap_between(cap["rect"], r)
                    if d < best_d:
                        best, best_d = idx, d
                if best is None:
                    warnings.append(f"p.{pno}: caption 'Figure {cap['label']}' has no image nearby")
                else:
                    pairs.append((regions[best], cap))
                    used.add(best)
            if keep_unlabelled:
                for idx, region in enumerate(regions):
                    if idx not in used:
                        pairs.append((region, None))
            for n, ((rect, kind), cap) in enumerate(pairs, 1):
                label = cap["label"] if cap else f"p{pno}-{n}"
                fid = f"{row['id']}-fig-{label}"
                path = img_dir / f"fig-{label}.png"
                img_dir.mkdir(parents=True, exist_ok=True)
                pix = page.get_pixmap(clip=grow(rect, 6) & page.rect, dpi=dpi)
                pix.save(path)
                figures.append({
                    "figure_id": fid, "doc_id": row["id"], "label": label,
                    "caption": cap["text"] if cap else "", "page": pno,
                    "bbox": [round(v, 1) for v in rect], "kind": kind,
                    "path": str(path.relative_to(out_dir)),
                    "width": pix.width, "height": pix.height,
                    "class_level": row.get("class_level", ""), "chapter": row.get("chapter", "")})
    return figures, warnings


NAME_RE = re.compile(r"^class[\s_-]*(\d{1,2})[\s_-]+(.+)$", re.I)


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def rows_from_pdfs(pdf_dir):
    """No registry.csv: build rows from file names (class_10_Our Environment.pdf
    -> id class10-our-environment), the same ids build_registry.py would make."""
    rows, used = [], set()
    for pdf in sorted(pdf_dir.rglob("*.pdf")):
        m = NAME_RE.match(pdf.stem)
        level, chapter = (m.group(1), re.sub(r"_+", " ", m.group(2)).strip()) if m else ("", pdf.stem)
        base = f"class{level}-{slugify(chapter)}" if m else slugify(pdf.stem)
        rid, n = base, 2
        while rid in used:
            rid, n = f"{base}-{n}", n + 1
        used.add(rid)
        rows.append({"id": rid, "file": str(pdf.relative_to(pdf_dir)), "class_level": level,
                     "chapter": chapter, "include": "yes"})
    return rows


def link_chunks(chunks_path, out_path, figures):
    by_doc = {}
    for f in figures:
        by_doc.setdefault(f["doc_id"], {})[f["label"]] = f["figure_id"]
    linked = 0
    with open(chunks_path, encoding="utf-8") as src, open(out_path, "w", encoding="utf-8") as dst:
        for line in src:
            c = json.loads(line)
            text = c.get("parent_text") or c["text"]
            labels = re.findall(r"(?:figure|fig\.)\s*(\d+(?:\.\d+)*)", text, re.I)
            ids = [by_doc.get(c["doc_id"], {}).get(l) for l in dict.fromkeys(labels)]
            c["figure_ids"] = [i for i in ids if i]
            linked += bool(c["figure_ids"])
            dst.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Linked figures to {linked} chunks -> {out_path}")
    if not linked:
        chunk_ids = set()
        with open(chunks_path, encoding="utf-8") as f:
            for line in f:
                chunk_ids.add(json.loads(line)["doc_id"])
        print("  No chunk matched. Chunk doc_ids look like:", sorted(chunk_ids)[:3])
        print("  Figure doc_ids look like:", sorted(by_doc)[:3])
        print("  They must be identical (or the chunks mention no 'Figure N.N').")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="registry.csv", type=Path)
    ap.add_argument("--pdf-dir", required=True, type=Path)
    ap.add_argument("--out-dir", default=Path("figures"), type=Path)
    ap.add_argument("--only", help="comma-separated ids")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument("--keep-unlabelled", action="store_true")
    ap.add_argument("--link-chunks", type=Path)
    ap.add_argument("--linked-out", type=Path)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.registry.exists():
        rows = list(csv.DictReader(args.registry.open(newline="", encoding="utf-8")))
    else:
        print(f"{args.registry} not found: building the list from the PDFs in {args.pdf_dir}")
        rows = rows_from_pdfs(args.pdf_dir)
    only = {x.strip().lower() for x in args.only.split(",")} if args.only else None
    all_figs = []
    for row in rows:
        names = {row["id"].lower(), Path(row["file"]).stem.lower(), Path(row["file"]).name.lower()}
        if only and not (names & only):
            continue
        if not only and row.get("include", "yes").strip().lower() != "yes":
            continue
        if not (args.pdf_dir / row["file"]).exists():
            print(f"MISSING {row['file']}")
            continue
        figs, warns = process_pdf(row, args.pdf_dir, args.out_dir, args.dpi,
                                  args.keep_unlabelled, args.max_pages)
        print(f"{row['id']}: {len(figs)} figures saved")
        for w in warns:
            print(f"    warning: {w}")
        all_figs += figs
    with (args.out_dir / "figures.jsonl").open("w", encoding="utf-8") as f:
        for fig in all_figs:
            f.write(json.dumps(fig, ensure_ascii=False) + "\n")
    print(f"\n{len(all_figs)} figures -> {args.out_dir}/figures.jsonl")
    if args.link_chunks:
        link_chunks(args.link_chunks, args.linked_out or args.link_chunks.with_suffix(".fig.jsonl"), all_figs)


if __name__ == "__main__":
    main()