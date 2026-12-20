"""Phase 4 deterministic offline unit tests for 2-pass Sarvam 105B generator."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.services.generator import (
    GeneratedStudyContent,
    extract_locked_glossary,
    generate_calibrated_module,
    pack_chunks_for_prompt,
    parse_llm_json,
    sanitize_audio_script,
)
from app.services.ingestion import DocumentChunk, IngestedChapter


def _mock_completion_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _sample_recursion_chapter() -> IngestedChapter:
    chapter_id = "nptel-recursion-01"
    chunks = [
        DocumentChunk(
            chunkId=f"{chapter_id}_c000",
            chapterId=chapter_id,
            chapterTitle="Recursion and Call Stack",
            section="1.1 Introduction to Recursion",
            page=1,
            pageEnd=1,
            text=(
                "Recursion occurs when a function calls itself. Every recursive "
                "function needs a base case to terminate cleanly."
            ),
            charCount=114,
            hasEquation=False,
            hasCode=False,
        ),
        DocumentChunk(
            chunkId=f"{chapter_id}_c001",
            chapterId=chapter_id,
            chapterTitle="Recursion and Call Stack",
            section="1.2 Call Stack Execution",
            page=2,
            pageEnd=2,
            text=(
                "Each recursive call pushes a new stack frame onto the call stack. "
                "For factorial(n), time complexity is O(n)."
            ),
            charCount=108,
            hasEquation=True,
            hasCode=False,
        ),
        DocumentChunk(
            chunkId=f"{chapter_id}_c002",
            chapterId=chapter_id,
            chapterTitle="Recursion and Call Stack",
            section="1.3 Factorial Example",
            page=3,
            pageEnd=3,
            text="```python\ndef factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n```",
            charCount=90,
            hasEquation=False,
            hasCode=True,
        ),
    ]
    return IngestedChapter(
        chapterId=chapter_id,
        title="Recursion and Call Stack",
        filename="nptel_recursion.pdf",
        pageCount=3,
        parserUsed="pymupdf_fallback",
        fallbackReason="test_fixture",
        chunks=chunks,
    )


def _valid_pass1_json() -> str:
    return json.dumps(
        {
            "glossary": [
                {
                    "term": "recursion",
                    "hindiCue": "जब कोई function खुद को call करता है",
                    "page": 1,
                },
                {
                    "term": "base case",
                    "hindiCue": "वह शर्त जहाँ recursion रुकता है",
                    "page": 1,
                },
                {
                    "term": "call stack",
                    "hindiCue": "function calls को क्रम में रखने वाली memory stack",
                    "page": 2,
                },
            ]
        },
        ensure_ascii=False,
    )


def _valid_pass2_json(summary_page: int = 1, summary_section: str = "1.1 Introduction to Recursion") -> str:
    return json.dumps(
        {
            "summaryBlocks": [
                {
                    "heading": "Recursion क्या है?",
                    "codeMixedBody": (
                        "जब कोई function किसी problem को छोटे हिस्सों में बाँटकर खुद को call करता है, "
                        "तो उसे recursion कहते हैं। बिना base case के call stack भर सकता है।"
                    ),
                    "sourceCitation": {
                        "section": summary_section,
                        "page": summary_page,
                    },
                    "lowConfidence": False,
                },
                {
                    "heading": "Call Stack और Stack Frame",
                    "codeMixedBody": (
                        "हर function call के लिए call stack पर एक नया frame बनता है। "
                        "Factorial की time complexity $O(n)$ होती है।"
                    ),
                    "sourceCitation": {
                        "section": "1.2 Call Stack Execution",
                        "page": 2,
                    },
                    "lowConfidence": False,
                },
                {
                    "heading": "Base Case की भूमिका",
                    "codeMixedBody": (
                        "Base case वह stopping condition है जो infinite recursion को रोकती है।"
                    ),
                    "sourceCitation": {
                        "section": "1.3 Factorial Example",
                        "page": 3,
                    },
                    "lowConfidence": False,
                },
            ],
            "workedExamples": [
                {
                    "problem": "Compute factorial(3) using recursion.",
                    "steps": [
                        "Call `factorial(3)` -> $3 \\times \\text{factorial}(2)$",
                        "Reach base case `factorial(1) = 1`",
                        "Unwind call stack: $3 \\times 2 \\times 1 = 6$",
                    ],
                    "finalAnswer": "6",
                    "sourceCitation": {
                        "section": "1.3 Factorial Example",
                        "page": 3,
                    },
                },
                {
                    "problem": "Trace call stack depth for factorial(4).",
                    "steps": [
                        "Frames pushed: factorial(4), factorial(3), factorial(2), factorial(1)",
                        "Maximum stack depth is 4 frames.",
                    ],
                    "finalAnswer": "4 frames",
                    "sourceCitation": {
                        "section": "1.2 Call Stack Execution",
                        "page": 2,
                    },
                },
            ],
            "quiz": [
                {
                    "question": "Which condition stops infinite recursion?",
                    "bloomLevel": "Remember",
                    "options": ["Base case", "Global variable", "Loop counter", "Heap size"],
                    "correctIndex": 0,
                    "explanationHindi": "Base case के मिलने पर recursion रुक जाता है।",
                },
                {
                    "question": "Where are active recursive function calls stored?",
                    "bloomLevel": "Understand",
                    "options": ["Hard disk", "Call stack", "ROM", "Cache line"],
                    "correctIndex": 1,
                    "explanationHindi": "हर call का frame call stack में store होता है।",
                },
                {
                    "question": "What is factorial(4)?",
                    "bloomLevel": "Apply",
                    "options": ["12", "16", "24", "32"],
                    "correctIndex": 2,
                    "explanationHindi": "$4 \\times 3 \\times 2 \\times 1 = 24$ होता है।",
                },
            ],
            "literalComparison": {
                "englishOriginal": "Without a base case, recursion causes a call stack overflow.",
                "literalHindiBad": "आधार मामले के बिना, पुनरावृत्ति एक कॉल ढेर अतिप्रवाह का कारण बनती है।",
                "bhashaSetuCodeMixed": "बिना base case के recursion से call stack overflow हो जाता है।",
            },
            "audioScript": (
                "नमस्ते students! आज हम recursion और call stack को सरल हिंदी में समझेंगे। "
                "जब कोई function खुद को call करता है, तो उसे recursion कहते हैं। "
                "हर call के साथ call stack में एक नया frame जुड़ता है, और base case आते ही "
                "function वापस लौटने लगता है।"
            ),
        },
        ensure_ascii=False,
    )


def test_parse_llm_json_handles_fences_and_latex_escape_traps() -> None:
    raw = (
        "Here is the JSON:\n"
        "```json\n"
        "{\n"
        '  "formula": "K = \\frac{1}{2} mv^2 + \\theta + \\beta + \\right) + \\nu + \\alpha + \\sum_{i=1}^n",\n'
        '  "items": [1, 2,],\n'
        "}\n"
        "```\n"
    )
    parsed = parse_llm_json(raw)
    assert isinstance(parsed, dict)
    formula = parsed["formula"]
    assert "\\frac{1}{2}" in formula
    assert "\\theta" in formula
    assert "\\beta" in formula
    assert "\\right)" in formula
    assert "\\nu" in formula
    assert "\\alpha" in formula
    assert "\\sum" in formula
    assert "\x0c" not in formula
    assert "\t" not in formula
    assert "\x08" not in formula
    assert "\r" not in formula
    assert parsed["items"] == [1, 2]


def test_sanitize_audio_script_strips_latex_and_respects_sentence_cap() -> None:
    base_sentence = (
        "नमस्ते students! आज हम $$F = ma$$ और kinetic energy \\frac{mv^2}{2} तथा "
        "work equals force \\times displacement को आसानी से समझेंगे। "
    )
    long_script = base_sentence * 30
    assert len(long_script) > 3000

    cleaned = sanitize_audio_script(long_script, max_chars=2300)
    assert len(cleaned) <= 2300
    assert "$" not in cleaned
    assert "\\" not in cleaned
    assert cleaned.endswith(("।", ".", "!", "?"))
    assert "बराबर" in cleaned
    assert "divided by" in cleaned
    assert "times" in cleaned
    assert re.search(r"[\u0900-\u097f]", cleaned)


def test_pack_chunks_samples_full_chapter_when_oversized() -> None:
    chunks = [
        DocumentChunk(
            chunkId=f"ch_c{idx:03d}",
            chapterId="ch",
            chapterTitle="Big Chapter",
            section=f"Section {idx + 1}",
            page=idx + 1,
            pageEnd=idx + 1,
            text=f"Chunk-{idx:02d} content. " + ("Detailed explanation of STEM topic. " * 45),
            charCount=1640,
            hasEquation=False,
            hasCode=False,
        )
        for idx in range(30)
    ]
    total_chars = sum(c.charCount for c in chunks)
    assert total_chars >= 48000

    packed = pack_chunks_for_prompt(chunks, max_chars=8000)
    assert len(packed) <= 8200
    assert "ch_c000" in packed
    assert "ch_c029" in packed
    # Verify middle section representation as well
    assert any(f"ch_c{mid:03d}" in packed for mid in range(10, 21))


def test_extract_locked_glossary_deduplicates_clamps_pages_and_enforces_64_char_cap() -> None:
    chapter = _sample_recursion_chapter()
    # Make chapter appear as 5 pages
    chapter = chapter.model_copy(update={"pageCount": 5})

    overlong_term = "VeryLongUndergraduateComputerScienceTechnicalTermExceedingSixtyFourChars"
    assert len(overlong_term) > 64

    payload = json.dumps(
        {
            "glossary": [
                {"term": "Recursion", "hindiCue": "आत्म-कॉल प्रक्रिया", "page": 1},
                {"term": "recursion", "hindiCue": "डुप्लीकेट प्रविष्टि", "page": 2},
                {"term": overlong_term, "hindiCue": "लंबा शब्द", "page": 99},
                {"term": "केवल हिंदी", "hindiCue": "लैटिन अक्षर नहीं", "page": 2},
                {"term": "the", "hindiCue": "stopword", "page": 1},
                {"term": "call stack", "hindiCue": "कॉल स्टैक मेमोरी", "page": 0},
            ]
        },
        ensure_ascii=False,
    )

    mock_client = MagicMock()
    mock_client.chat.completions.return_value = _mock_completion_response(payload)

    glossary = extract_locked_glossary(chapter, subject="CS", client=mock_client)

    terms_lower = [item.term.lower() for item in glossary]
    assert terms_lower.count("recursion") == 1
    assert "the" not in terms_lower
    assert "केवल हिंदी" not in terms_lower
    assert len(glossary) == 3

    for item in glossary:
        assert len(item.term) <= 64
        assert 1 <= item.page <= 5

    call_kwargs = mock_client.chat.completions.call_args.kwargs
    assert call_kwargs["reasoning_effort"] is None
    assert call_kwargs["model"] == "sarvam-105b"


def test_generate_calibrated_module_full_two_pass_flow() -> None:
    chapter = _sample_recursion_chapter()
    mock_client = MagicMock()
    mock_client.chat.completions.side_effect = [
        _mock_completion_response(_valid_pass1_json()),
        _mock_completion_response(_valid_pass2_json()),
    ]

    result = generate_calibrated_module(
        ingested=chapter,
        subject="CS",
        reading_level="intermediate",
        client=mock_client,
    )

    assert isinstance(result, GeneratedStudyContent)
    assert mock_client.chat.completions.call_count == 2
    assert result.chapterId == chapter.chapterId
    assert result.subject == "CS"
    assert result.readingLevel == "intermediate"
    assert len(result.lockedGlossary) == 3
    assert len(result.summaryBlocks) == 3
    assert len(result.workedExamples) == 2
    assert len(result.quiz) == 3
    assert len(result.audioScript) <= 2300
    assert "\\" not in result.audioScript
    assert "$" not in result.audioScript

    combined_body = " ".join(b.codeMixedBody for b in result.summaryBlocks)
    assert re.search(r"[\u0900-\u097f]", combined_body)
    assert "recursion" in combined_body.lower()
    assert "call stack" in combined_body.lower()
    assert "base case" in combined_body.lower()
    assert result.qualityWarnings == []


def test_reading_level_calibration_injected_into_prompt() -> None:
    chapter = _sample_recursion_chapter()
    glossary = extract_locked_glossary.__wrapped__ if hasattr(extract_locked_glossary, "__wrapped__") else None
    del glossary

    captured_prompts: dict[str, str] = {}
    for level in ("beginner", "exam_ready"):
        mock_client = MagicMock()
        mock_client.chat.completions.side_effect = [
            _mock_completion_response(_valid_pass1_json()),
            _mock_completion_response(_valid_pass2_json()),
        ]
        generate_calibrated_module(
            ingested=chapter,
            subject="CS",
            reading_level=level,
            client=mock_client,
        )
        pass2_messages = mock_client.chat.completions.call_args_list[1].kwargs["messages"]
        captured_prompts[level] = pass2_messages[0]["content"]

    assert "BEGINNER LEVEL" in captured_prompts["beginner"]
    assert "analogy" in captured_prompts["beginner"].lower()
    assert "EXAM_READY LEVEL" in captured_prompts["exam_ready"]
    assert "revision" in captured_prompts["exam_ready"].lower()
    assert captured_prompts["beginner"] != captured_prompts["exam_ready"]


def test_invalid_json_triggers_single_repair_retry_and_succeeds() -> None:
    chapter = _sample_recursion_chapter()
    mock_client = MagicMock()
    mock_client.chat.completions.side_effect = [
        _mock_completion_response(_valid_pass1_json()),
        _mock_completion_response('{"summaryBlocks": [BROKEN TRUNCATED JSON'),
        _mock_completion_response(_valid_pass2_json()),
    ]

    result = generate_calibrated_module(
        ingested=chapter,
        subject="CS",
        reading_level="intermediate",
        client=mock_client,
    )

    assert mock_client.chat.completions.call_count == 3
    assert len(result.summaryBlocks) == 3
    # Repair turn must use temperature=0.1
    assert mock_client.chat.completions.call_args_list[2].kwargs["temperature"] == 0.1


def test_ungrounded_citation_flips_low_confidence_and_records_warning() -> None:
    chapter = _sample_recursion_chapter()
    mock_client = MagicMock()
    mock_client.chat.completions.side_effect = [
        _mock_completion_response(_valid_pass1_json()),
        _mock_completion_response(_valid_pass2_json(summary_page=42)),
    ]

    result = generate_calibrated_module(
        ingested=chapter,
        subject="CS",
        reading_level="intermediate",
        client=mock_client,
    )

    assert result.summaryBlocks[0].sourceCitation.page == 3
    assert result.summaryBlocks[0].lowConfidence is True
    assert any("42" in warn and "clamped" in warn for warn in result.qualityWarnings)


def test_sdk_kwarg_compatibility_fallback() -> None:
    chapter = _sample_recursion_chapter()

    class LegacyChatAPI:
        def __init__(self) -> None:
            self.calls = 0

        def completions(self, *, model, messages, temperature, max_tokens, response_format=None):
            # Explicitly rejects `reasoning_effort`, forcing TypeError fallback
            del model, messages, temperature, max_tokens, response_format
            self.calls += 1
            if self.calls == 1:
                return _mock_completion_response(_valid_pass1_json())
            return _mock_completion_response(_valid_pass2_json())

    legacy_client = SimpleNamespace(chat=LegacyChatAPI())

    result = generate_calibrated_module(
        ingested=chapter,
        subject="CS",
        reading_level="beginner",
        client=legacy_client,
    )

    assert legacy_client.chat.calls == 2
    assert len(result.summaryBlocks) == 3
