"""CLI calibration tool for tuning Phase 3 RAG confidence thresholds on STEM chapters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.ingestion import IngestedChapter, ingest_pdf  # noqa: E402
from app.services.rag import ChapterRAGStore  # noqa: E402


def _build_default_queries(ingested: IngestedChapter) -> list[str]:
    in_syllabus: list[str] = []
    for chunk in ingested.chunks[:2]:
        words = [w for w in chunk.text.replace("\n", " ").split() if len(w) >= 3][:5]
        if words:
            in_syllabus.append(" ".join(words))
        elif chunk.section:
            in_syllabus.append(chunk.section)

    if not in_syllabus:
        in_syllabus.append(ingested.title)

    out_of_syllabus = [
        "Shakespeare Macbeth Act 3 soliloquy medieval poetry",
        "organic chemistry benzene ring nitration reaction",
    ]
    return in_syllabus + out_of_syllabus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate hybrid RAG confidence threshold on a PDF or .chunks.json file."
    )
    parser.add_argument(
        "input_path", help="Path to a STEM PDF file or a .chunks.json file."
    )
    parser.add_argument(
        "--local-embeddings",
        action="store_true",
        help="Use offline LocalHashEmbeddingFunction and PyMuPDF fallback.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.59,
        help="Confidence threshold below which lowConfidence=True triggers (default: 0.59).",
    )
    parser.add_argument(
        "--queries",
        nargs="+",
        default=None,
        help="Optional explicit list of test queries to evaluate.",
    )
    args = parser.parse_args(argv)

    target = Path(args.input_path)
    if not target.is_file():
        print(f"ERROR: Input file not found: {target}", file=sys.stderr)
        return 1

    if target.name.endswith(".json"):
        ingested = IngestedChapter.model_validate_json(
            target.read_text(encoding="utf-8")
        )
    else:
        ingested = ingest_pdf(
            pdf_bytes=target.read_bytes(),
            filename=target.name,
            prefer_doc_ai=not args.local_embeddings,
        )

    store = ChapterRAGStore(
        prefer_sarvam_embeddings=not args.local_embeddings,
        confidence_threshold=args.threshold,
        use_ephemeral_chroma=True,
    )
    indexed_count = store.index_chapter(ingested, persist_chunks=False)
    queries = args.queries if args.queries else _build_default_queries(ingested)

    print(
        f"Chapter: {ingested.chapterId} | Chunks: {indexed_count} | "
        f"Threshold: {args.threshold:.2f}"
    )
    print(
        f"{'Query':<44} | {'TopSim':>6} | {'Dense':>6} | {'BM25Cov':>7} | "
        f"{'LowConf':>7} | Top Citation"
    )
    print("-" * 112)

    for query in queries:
        res = store.retrieve(
            chapter_id=ingested.chapterId,
            query=query,
            top_k=4,
            threshold=args.threshold,
        )
        top_cit = (
            f"{res.chunks[0].section}, p.{res.chunks[0].page}"
            if res.chunks
            else "None"
        )
        q_display = query if len(query) <= 44 else query[:41] + "..."
        print(
            f"{q_display:<44} | {res.topSimilarity:>6.4f} | "
            f"{res.topDenseSimilarity:>6.4f} | {res.bm25Coverage:>7.4f} | "
            f"{str(res.lowConfidence):>7} | {top_cit}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
