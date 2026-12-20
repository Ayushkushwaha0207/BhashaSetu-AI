"""Regional Hindi accent ASR WER and English STEM keyterm retention benchmark CLI."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.bundle_store import get_bundle_store  # noqa: E402
from app.services.speech import SpeechError, transcribe_student_doubt  # noqa: E402

PUNCT_STRIP_RE = re.compile(r"[।॥.,!?;:'\"()\[\]{}]")


def _normalize_words(text: str) -> list[str]:
    lowered = text.lower().strip()
    cleaned = PUNCT_STRIP_RE.sub(" ", lowered)
    return [tok for tok in cleaned.split() if tok]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute normalized Levenshtein word error rate between ``reference`` and ``hypothesis``."""
    ref_words = _normalize_words(reference)
    hyp_words = _normalize_words(hypothesis)

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    m = len(ref_words)
    n = len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return round(dp[m][n] / m, 4)


def compute_keyterm_retention(
    expected_terms: list[str], hypothesis: str
) -> tuple[float, list[str], list[str]]:
    """Compute case-insensitive STEM keyterm retention ratio and matched/missed lists."""
    if not expected_terms:
        return 1.0, [], []

    hyp_clean = re.sub(
        r"\s+", " ", PUNCT_STRIP_RE.sub(" ", hypothesis.lower())
    ).strip()

    matched: list[str] = []
    missed: list[str] = []
    for raw_term in expected_terms:
        norm_term = re.sub(
            r"\s+", " ", PUNCT_STRIP_RE.sub(" ", raw_term.lower())
        ).strip()
        if not norm_term:
            continue

        if re.fullmatch(r"[a-z0-9\s_-]+", norm_term):
            found = bool(
                re.search(rf"(?<!\w){re.escape(norm_term)}(?!\w)", hyp_clean)
            )
        else:
            found = norm_term in hyp_clean

        if found:
            matched.append(raw_term)
        else:
            missed.append(raw_term)

    total = len(matched) + len(missed)
    ratio = round(len(matched) / total, 4) if total else 1.0
    return ratio, matched, missed


def render_accent_markdown_report(records: list[dict[str, Any]]) -> str:
    """Format regional accent ASR benchmark results into a clean Markdown report."""
    lines = [
        "# Regional Hindi Accent ASR Benchmark (`saaras:v4` `codemix`)",
        "",
        "| Clip ID | Region/Accent | Expected Terms | WER | Keyterm Retention | Missed Terms |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for rec in records:
        expected_str = ", ".join(rec.get("expectedTerms") or []) or "-"
        missed_str = ", ".join(rec.get("missedTerms") or []) or "None"
        wer_val = float(rec.get("wer", 0.0))
        ret_pct = float(rec.get("retention", 0.0)) * 100
        lines.append(
            f"| {rec.get('clipId', '-')} | {rec.get('regionAccent', '-')} | "
            f"{expected_str} | {wer_val:.4f} | {ret_pct:.1f}% | {missed_str} |"
        )

    if records:
        mean_wer = statistics.mean(float(r.get("wer", 0.0)) for r in records)
        mean_ret = statistics.mean(float(r.get("retention", 0.0)) for r in records) * 100
        lines.extend(
            [
                "",
                "## Aggregate Summary",
                f"- **Clips Evaluated:** {len(records)}",
                f"- **Mean WER:** `{mean_wer:.4f}`",
                f"- **Mean STEM Keyterm Retention:** `{mean_ret:.1f}%`",
            ]
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Saaras v4 codemix WER & STEM keyterm retention across Hindi accents."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to accent benchmark manifest JSON.",
    )
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "evaluation" / "accent_test_log.md"),
        help="Output Markdown log path.",
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        manifest_path = REPO_ROOT / args.manifest
    if not manifest_path.is_file():
        print(f"ERROR: Manifest not found: {args.manifest}", file=sys.stderr)
        return 1

    clips = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_store = get_bundle_store()
    bundle_store.hydrate_from_disk()

    records: list[dict[str, Any]] = []
    for clip in clips:
        audio_path = Path(clip["audioPath"])
        if not audio_path.is_file():
            audio_path = REPO_ROOT / clip["audioPath"]
        if not audio_path.is_file():
            print(f"ERROR: Audio clip missing: {clip['audioPath']}", file=sys.stderr)
            return 1

        chapter_id = clip.get("chapterId")
        locked_terms = (
            bundle_store.get_locked_terms(chapter_id) if chapter_id else []
        )
        expected_terms = list(clip.get("expectedTerms") or [])
        keyterms = locked_terms if locked_terms else expected_terms

        try:
            asr_res = transcribe_student_doubt(
                audio_bytes=audio_path.read_bytes(),
                filename=audio_path.name,
                locked_terms=keyterms,
            )
        except (SpeechError, RuntimeError) as exc:
            print(f"ERROR transcribing {clip['clipId']}: {exc}", file=sys.stderr)
            return 1

        wer = compute_wer(clip["referenceTranscript"], asr_res.transcript)
        retention, _, missed = compute_keyterm_retention(
            expected_terms, asr_res.transcript
        )
        records.append(
            {
                "clipId": clip["clipId"],
                "regionAccent": clip["regionAccent"],
                "expectedTerms": expected_terms,
                "wer": wer,
                "retention": retention,
                "missedTerms": missed,
            }
        )

    report_md = render_accent_markdown_report(records)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_md, encoding="utf-8")
    print(f"Wrote regional accent ASR report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
