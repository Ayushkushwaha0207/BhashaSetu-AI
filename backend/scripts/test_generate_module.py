"""CLI tool to generate and audit a two-pass bilingual STEM module from a PDF or chunks JSON."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.generator import (  # noqa: E402
    GenerationError,
    generate_calibrated_module,
)
from app.services.ingestion import (  # noqa: E402
    IngestedChapter,
    IngestionError,
    ingest_pdf,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate and audit a terminology-locked bilingual STEM study module."
    )
    parser.add_argument(
        "input_path", help="Path to a STEM PDF file or a .chunks.json file."
    )
    parser.add_argument(
        "--subject",
        required=True,
        choices=["CS", "Physics"],
        help="STEM subject domain.",
    )
    parser.add_argument(
        "--level",
        required=True,
        choices=["beginner", "intermediate", "exam_ready"],
        help="Target reading level calibration.",
    )
    parser.add_argument(
        "--fallback-ingest",
        action="store_true",
        help="Force PyMuPDF fallback parser when loading a PDF.",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Optional output path to save GeneratedStudyContent JSON.",
    )
    args = parser.parse_args(argv)

    target = Path(args.input_path)
    if not target.is_file():
        print(f"ERROR: Input file not found: {target}", file=sys.stderr)
        return 1

    try:
        if target.name.endswith(".json"):
            ingested = IngestedChapter.model_validate_json(
                target.read_text(encoding="utf-8")
            )
        else:
            ingested = ingest_pdf(
                pdf_bytes=target.read_bytes(),
                filename=target.name,
                prefer_doc_ai=not args.fallback_ingest,
            )

        result = generate_calibrated_module(
            ingested=ingested,
            subject=args.subject,
            reading_level=args.level,
        )
    except (IngestionError, GenerationError, RuntimeError) as exc:
        print(f"GENERATION ERROR: {exc}", file=sys.stderr)
        return 1

    bloom_counts = Counter(q.bloomLevel for q in result.quiz)
    backslash_count = result.audioScript.count("\\")

    print("=== BhashaSetu AI | Phase 4 Module Quality Audit ===")
    print(f"chapterId       : {result.chapterId}")
    print(f"title           : {result.title}")
    print(f"subject / level : {result.subject} / {result.readingLevel}")
    print(f"lockedGlossary  : {len(result.lockedGlossary)} terms")
    print(
        "  first 10      : "
        + ", ".join(item.term for item in result.lockedGlossary[:10])
    )
    print(f"summaryBlocks   : {len(result.summaryBlocks)}")
    print(f"workedExamples  : {len(result.workedExamples)}")
    print(
        f"quiz            : {len(result.quiz)} "
        f"(Remember={bloom_counts.get('Remember', 0)}, "
        f"Understand={bloom_counts.get('Understand', 0)}, "
        f"Apply={bloom_counts.get('Apply', 0)})"
    )
    print(
        f"audioScript     : {len(result.audioScript)} chars (<=2300 OK: {len(result.audioScript) <= 2300}) "
        f"| raw_backslashes={backslash_count}"
    )
    print("\n--- Literal Comparison Preview ---")
    print(f"English Original    : {result.literalComparison.englishOriginal}")
    print(f"Literal Hindi (Bad) : {result.literalComparison.literalHindiBad}")
    print(f"BhashaSetu Mixed    : {result.literalComparison.bhashaSetuCodeMixed}")
    print("\n--- Quality Warnings ---")
    if result.qualityWarnings:
        for warn in result.qualityWarnings:
            print(f"  - {warn}")
    else:
        print("  None (all grounding & script checks clean)")

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nSaved JSON output to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
