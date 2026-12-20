"""CLI tool to compile NPTEL/NCERT PDFs into verified <2 MB offline preset bundles."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.bundle_store import BundleStoreError, get_bundle_store  # noqa: E402
from app.services.generator import GenerationError  # noqa: E402
from app.services.ingestion import IngestionError  # noqa: E402
from app.services.preset_compiler import (  # noqa: E402
    OFFLINE_BUDGET_BYTES,
    BundleMetricRecord,
    PresetError,
    PresetManifestEntry,
    compile_single_preset,
)
from app.services.rag import RAGError, get_rag_store  # noqa: E402
from app.services.speech import SpeechError  # noqa: E402


def _resolve_pdf_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    repo_relative = REPO_ROOT / raw_path
    if repo_relative.is_file():
        return repo_relative
    return repo_relative


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile NPTEL CS / NCERT Physics PDFs into <2 MB offline preset bundles."
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to presets_manifest.json (e.g. ../evaluation/presets_manifest.json).",
    )
    parser.add_argument("--pdf", default=None, help="Single-PDF mode: path to PDF.")
    parser.add_argument("--preset-id", default=None, help="Single-PDF mode: presetId.")
    parser.add_argument("--title", default=None, help="Single-PDF mode: display title.")
    parser.add_argument(
        "--subject", choices=["CS", "Physics"], default=None, help="Single-PDF mode: subject."
    )
    parser.add_argument(
        "--level",
        choices=["beginner", "intermediate", "exam_ready"],
        default=None,
        help="Single-PDF mode: reading level.",
    )
    parser.add_argument(
        "--fallback-ingest",
        action="store_true",
        help="Use PyMuPDF fallback parser instead of Sarvam Document AI.",
    )
    parser.add_argument(
        "--metrics-out",
        default=str(REPO_ROOT / "evaluation" / "bundle_metrics.json"),
        help="Output path for bundle_metrics.json.",
    )
    args = parser.parse_args(argv)

    entries: list[PresetManifestEntry] = []
    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_file():
            manifest_path = REPO_ROOT / args.manifest
        if not manifest_path.is_file():
            print(f"ERROR: Manifest file not found: {args.manifest}", file=sys.stderr)
            return 1
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = [PresetManifestEntry.model_validate(item) for item in raw_manifest]
    else:
        missing = [
            flag
            for flag, val in (
                ("--pdf", args.pdf),
                ("--preset-id", args.preset_id),
                ("--title", args.title),
                ("--subject", args.subject),
                ("--level", args.level),
            )
            if not val
        ]
        if missing:
            parser.error(
                "Provide --manifest OR all single-PDF arguments: "
                + ", ".join(missing)
            )
        entries = [
            PresetManifestEntry(
                presetId=args.preset_id,
                pdfPath=args.pdf,
                title=args.title,
                subject=args.subject,
                readingLevel=args.level,
            )
        ]

    rag_store = get_rag_store()
    rag_store.hydrate_from_disk()
    bundle_store = get_bundle_store()
    bundle_store.hydrate_from_disk()

    metrics: list[BundleMetricRecord] = []
    had_failure = False

    print(
        f"{'Preset ID':<38} | {'JSON KB':>8} | {'Opus KB':>8} | "
        f"{'Total KB':>8} | {'Budget %':>8} | Status"
    )
    print("-" * 96)

    for entry in entries:
        pdf_path = _resolve_pdf_path(entry.pdfPath)
        if not pdf_path.is_file():
            print(
                f"{entry.presetId:<38} | {'-':>8} | {'-':>8} | "
                f"{'-':>8} | {'-':>8} | FAIL (Missing PDF: {entry.pdfPath})"
            )
            had_failure = True
            continue

        try:
            _, metric = compile_single_preset(
                pdf_bytes=pdf_path.read_bytes(),
                filename=pdf_path.name,
                preset_id=entry.presetId,
                title=entry.title,
                subject=entry.subject,
                reading_level=entry.readingLevel,
                rag_store=rag_store,
                bundle_store=bundle_store,
                prefer_doc_ai=not args.fallback_ingest,
            )
            metrics.append(metric)
            print(
                f"{metric.chapterId:<38} | "
                f"{metric.jsonBytes / 1024:>8.1f} | "
                f"{metric.audioBytes / 1024:>8.1f} | "
                f"{metric.totalBundleBytes / 1024:>8.1f} | "
                f"{metric.budgetUtilizationPct:>7.1f}% | OK"
            )
        except (
            PresetError,
            IngestionError,
            RAGError,
            GenerationError,
            SpeechError,
            BundleStoreError,
            RuntimeError,
        ) as exc:
            print(
                f"{entry.presetId:<38} | {'-':>8} | {'-':>8} | "
                f"{'-':>8} | {'-':>8} | FAIL ({exc})"
            )
            had_failure = True

    if metrics:
        out_path = Path(args.metrics_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "budgetBytes": OFFLINE_BUDGET_BYTES,
            "generatedAtUtc": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "presets": [m.model_dump() for m in metrics],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nUpdated bundle metrics at: {out_path}")

    return 1 if had_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
