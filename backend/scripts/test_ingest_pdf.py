"""CLI diagnostic tool to inspect PDF ingestion on real NPTEL/NCERT STEM PDFs."""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.ingestion import IngestionError, ingest_pdf  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect Phase 2 layout-aware STEM PDF ingestion and semantic chunking."
    )
    parser.add_argument("pdf_path", help="Path to the input PDF file.")
    parser.add_argument(
        "--fallback-only",
        action="store_true",
        help="Skip Sarvam Document AI and force PyMuPDF fallback parser.",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Optional output path to save IngestedChapter JSON.",
    )
    args = parser.parse_args(argv)

    pdf_file = Path(args.pdf_path)
    if not pdf_file.is_file():
        print(f"ERROR: PDF file not found: {pdf_file}", file=sys.stderr)
        return 1

    try:
        pdf_bytes = pdf_file.read_bytes()
        ingested = ingest_pdf(
            pdf_bytes=pdf_bytes,
            filename=pdf_file.name,
            prefer_doc_ai=not args.fallback_only,
        )
    except IngestionError as exc:
        print(f"INGESTION ERROR [{exc.error_code}]: {exc.message}", file=sys.stderr)
        return 1

    char_counts = [chunk.charCount for chunk in ingested.chunks]
    eq_count = sum(1 for chunk in ingested.chunks if chunk.hasEquation)
    code_count = sum(1 for chunk in ingested.chunks if chunk.hasCode)
    unclosed_fences = sum(
        1 for chunk in ingested.chunks if chunk.text.count("```") % 2 != 0
    )
    unclosed_math = sum(
        1 for chunk in ingested.chunks if chunk.text.count("$$") % 2 != 0
    )

    print("=== BhashaSetu AI | Phase 2 Ingestion Report ===")
    print(f"chapterId      : {ingested.chapterId}")
    print(f"title          : {ingested.title}")
    print(f"pageCount      : {ingested.pageCount}")
    print(f"parserUsed     : {ingested.parserUsed}")
    print(f"fallbackReason : {ingested.fallbackReason}")
    print(f"totalChunks    : {len(ingested.chunks)}")
    print(
        "chunkChars     : "
        f"min={min(char_counts)} median={int(statistics.median(char_counts))} max={max(char_counts)}"
    )
    print(f"equationChunks : {eq_count}")
    print(f"codeChunks     : {code_count}")
    print(f"unclosedFences : {unclosed_fences}")
    print(f"unclosedMath$$ : {unclosed_math}")
    print("\n--- First 3 Chunks Preview ---")
    for chunk in ingested.chunks[:3]:
        preview = chunk.text.replace("\n", " ")[:140]
        print(
            f"[{chunk.chunkId} | {chunk.section} | Page {chunk.page}-{chunk.pageEnd} | {chunk.charCount} chars] "
            f"{preview}"
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(ingested.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nSaved JSON output to: {out_path}")

    if unclosed_fences > 0 or unclosed_math > 0:
        print(
            "INTEGRITY CHECK FAILED: Found unclosed code fences or display math delimiters.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
