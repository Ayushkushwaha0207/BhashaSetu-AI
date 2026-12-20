"""Automated Responsible AI, citation grounding & <2 MB preset bundle auditor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.bundle_store import get_bundle_store  # noqa: E402
from app.services.preset_compiler import (  # noqa: E402
    AUDIT_CHECK_KEYS,
    audit_compiled_preset,
)
from app.services.rag import get_rag_store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit compiled preset bundles for schema, <2 MB budget, and Responsible AI guardrails."
    )
    parser.add_argument(
        "--chapter-id",
        default=None,
        help="Optional single preset chapterId to audit.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with exit code 1 if zero preset bundles are present.",
    )
    args = parser.parse_args(argv)

    rag_store = get_rag_store()
    rag_store.hydrate_from_disk()
    bundle_store = get_bundle_store()
    bundle_store.hydrate_from_disk()

    if args.chapter_id:
        target_ids = [args.chapter_id]
    else:
        target_ids = [b.chapterId for b in bundle_store.list_bundles()]

    if not target_ids:
        print("No compiled preset bundles found.")
        return 1 if args.strict else 0

    any_failed = False
    for chapter_id in target_ids:
        report = audit_compiled_preset(
            chapter_id=chapter_id,
            bundle_store=bundle_store,
            rag_store=rag_store,
        )
        status = "PASS" if report.passed else "FAIL"
        print(f"=== {report.chapterId} | {status} ===")
        for key in AUDIT_CHECK_KEYS:
            mark = "PASS" if report.checks.get(key) else "FAIL"
            print(f"  [{mark}] {key}")
        for warn in report.warnings:
            print(f"  WARNING: {warn}")
        for err in report.errors:
            print(f"  ERROR: {err}")
        if not report.passed:
            any_failed = True

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
