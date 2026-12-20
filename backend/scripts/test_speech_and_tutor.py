"""CLI tester for Bulbul v4 Flash Opus TTS, Saaras v4 ASR, and Dual-Mode Tutor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import TutorChatRequest  # noqa: E402
from app.services.bundle_store import get_bundle_store  # noqa: E402
from app.services.rag import RAGError, get_rag_store  # noqa: E402
from app.services.speech import (  # noqa: E402
    SpeechError,
    synthesize_opus_explainer,
    transcribe_student_doubt,
)
from app.services.tutor import TutorError, run_tutor_turn  # noqa: E402


def _handle_tts(args: argparse.Namespace) -> int:
    audio_bytes, meta = synthesize_opus_explainer(
        script_text=args.text,
        chapter_id="cli-tts-demo",
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio_bytes)
    size_kb = round(len(audio_bytes) / 1024, 2)
    print(
        f"TTS PASS | out={out_path} | size_kb={size_kb} KB | "
        f"sample_rate={meta.sampleRate} Hz | est_duration={meta.durationSec}s"
    )
    return 0


def _handle_asr(args: argparse.Namespace) -> int:
    audio_file = Path(args.audio)
    if not audio_file.is_file():
        print(f"ERROR: Audio file not found: {audio_file}", file=sys.stderr)
        return 1

    keyterms = (
        [t.strip() for t in args.keyterms.split(",") if t.strip()]
        if args.keyterms
        else []
    )
    res = transcribe_student_doubt(
        audio_bytes=audio_file.read_bytes(),
        filename=audio_file.name,
        locked_terms=keyterms,
    )
    print(f"ASR PASS | detected_language={res.detectedLanguage}")
    print(f"Transcript: {res.transcript}")
    return 0


def _handle_tutor(args: argparse.Namespace) -> int:
    rag_store = get_rag_store()
    rag_store.hydrate_from_disk()
    bundle_store = get_bundle_store()
    bundle_store.hydrate_from_disk()

    locked_terms = bundle_store.get_locked_terms(args.chapter_id)
    req = TutorChatRequest(
        chapterId=args.chapter_id,
        mode=args.mode,
        message=args.message,
        readingLevel=args.level,
    )
    res = run_tutor_turn(
        request=req,
        rag_store=rag_store,
        locked_terms=locked_terms,
    )
    print(f"TUTOR PASS | mode={args.mode} | lowConfidence={res.lowConfidence}")
    print(f"Reply:\n{res.reply}")
    print(
        "Citations: "
        + (", ".join(f"{c.section} (p.{c.page})" for c in res.citations) or "None")
    )
    if res.teacherNotice:
        print(f"Teacher Notice: {res.teacherNotice}")
    if res.examCoachFeedback:
        print(f"Exam Coach Feedback:\n{res.examCoachFeedback.model_dump_json(indent=2)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLI tester for BhashaSetu AI TTS, ASR, and Dual-Mode Tutor."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tts_parser = subparsers.add_parser("tts", help="Synthesize Opus narration via Bulbul v4 Flash.")
    tts_parser.add_argument("--text", required=True, help="Hindi-English spoken script.")
    tts_parser.add_argument("--out", default="output.opus", help="Output .opus path.")

    asr_parser = subparsers.add_parser("asr", help="Transcribe student audio via Saaras v4 codemix.")
    asr_parser.add_argument("--audio", required=True, help="Path to audio clip.")
    asr_parser.add_argument("--keyterms", default="", help="Comma-separated locked STEM terms.")

    tutor_parser = subparsers.add_parser("tutor", help="Run a tutor chat turn against hydrated RAG.")
    tutor_parser.add_argument("--chapter-id", required=True, help="Indexed chapterId.")
    tutor_parser.add_argument(
        "--mode", required=True, choices=["socratic", "exam_coach"], help="Tutor mode."
    )
    tutor_parser.add_argument("--message", required=True, help="Doubt or drafted English answer.")
    tutor_parser.add_argument(
        "--level",
        default="intermediate",
        choices=["beginner", "intermediate", "exam_ready"],
        help="Reading level calibration.",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "tts":
            return _handle_tts(args)
        if args.command == "asr":
            return _handle_asr(args)
        return _handle_tutor(args)
    except (SpeechError, TutorError, RAGError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
