"""Phase 5 deterministic offline unit & integration tests for TTS, ASR, Tutor & live API routes."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.config import get_settings
from app.main import app
from app.schemas import (
    AudioMeta,
    ChapterBundle,
    ErrorResponse,
    GlossaryItem,
    LiteralComparison,
    QuizQuestion,
    SourceCitation,
    SummaryBlock,
    TranscribeResponse,
    TutorChatRequest,
    TutorChatResponse,
    WorkedExample,
)
from app.services.bundle_store import (
    BundleStoreError,
    ChapterBundleStore,
    reset_bundle_store,
)
from app.services.ingestion import DocumentChunk, IngestedChapter
from app.services.rag import (
    TEACHER_NOTICE_BILINGUAL,
    ChapterRAGStore,
    reset_rag_store,
)
from app.services.speech import (
    SpeechError,
    synthesize_opus_explainer,
    transcribe_student_doubt,
)
from app.services.tutor import run_tutor_turn


def _build_recursion_pdf() -> bytes:
    with fitz.open() as doc:
        p1 = doc.new_page()
        p1.insert_text((72, 72), "1.1 Recursion and Call Stack", fontsize=14, fontname="hebo")
        p1.insert_text(
            (72, 106),
            "Recursion occurs when a function calls itself and stops at a base case.",
            fontsize=11,
            fontname="helv",
        )
        p2 = doc.new_page()
        p2.insert_text((72, 72), "1.2 Factorial Complexity", fontsize=14, fontname="hebo")
        p2.insert_text(
            (72, 106),
            "Each recursive call pushes a frame onto the call stack with O(n) space.",
            fontsize=11,
            fontname="helv",
        )
        return doc.tobytes()


def _sample_ingested_recursion() -> IngestedChapter:
    chapter_id = "ch-recursion-p5"
    return IngestedChapter(
        chapterId=chapter_id,
        title="Recursion and Call Stack",
        filename="recursion.pdf",
        pageCount=2,
        parserUsed="pymupdf_fallback",
        chunks=[
            DocumentChunk(
                chunkId=f"{chapter_id}_c000",
                chapterId=chapter_id,
                chapterTitle="Recursion and Call Stack",
                section="1.1 Recursion Basics",
                page=1,
                pageEnd=1,
                text="Recursion means a function calls itself until a base case is reached.",
                charCount=70,
                hasEquation=False,
                hasCode=False,
            ),
            DocumentChunk(
                chunkId=f"{chapter_id}_c001",
                chapterId=chapter_id,
                chapterTitle="Recursion and Call Stack",
                section="1.2 Call Stack",
                page=2,
                pageEnd=2,
                text="The call stack stores active stack frames; factorial(n) uses O(n) stack space.",
                charCount=79,
                hasEquation=True,
                hasCode=False,
            ),
        ],
    )


def _sample_bundle(chapter_id: str = "ch-1") -> ChapterBundle:
    return ChapterBundle(
        chapterId=chapter_id,
        title="Recursion and Call Stack",
        subject="CS",
        readingLevel="intermediate",
        lockedGlossary=[
            GlossaryItem(term="recursion", hindiCue="आत्म-कॉल", page=1),
            GlossaryItem(term="base case", hindiCue="रोकने की शर्त", page=1),
            GlossaryItem(term="call stack", hindiCue="कॉल स्टैक", page=2),
        ],
        summaryBlocks=[
            SummaryBlock(
                heading="Recursion",
                codeMixedBody="जब function खुद को call करता है तो recursion होता है।",
                sourceCitation=SourceCitation(section="1.1 Recursion Basics", page=1),
                lowConfidence=False,
            )
        ],
        workedExamples=[
            WorkedExample(
                problem="factorial(3)",
                steps=["3 * factorial(2)", "Base case factorial(1) = 1"],
                finalAnswer="6",
                sourceCitation=SourceCitation(section="1.2 Call Stack", page=2),
            )
        ],
        quiz=[
            QuizQuestion(
                question="What stops recursion?",
                bloomLevel="Remember",
                options=["Base case", "Loop"],
                correctIndex=0,
                explanationHindi="Base case recursion को रोकता है।",
            )
        ],
        literalComparison=LiteralComparison(
            englishOriginal="Recursion requires a base case.",
            literalHindiBad="पुनरावृत्ति को आधार मामला चाहिए।",
            bhashaSetuCodeMixed="Recursion के लिए base case ज़रूरी है।",
        ),
        audioMeta=AudioMeta(
            codec="opus",
            sampleRate=16000,
            durationSec=12,
            audioUrl=f"/api/chapters/{chapter_id}/audio.opus",
            sizeBytes=1024,
        ),
        totalBundleBytes=3072,
    )


def test_synthesize_opus_explainer_uses_16khz_v4_persona_and_decodes_base64() -> None:
    raw_opus_payload = b"OggS\x00\x02\x00\x00opus-head-and-frames-demo"
    encoded = base64.b64encode(raw_opus_payload).decode("ascii")

    mock_client = MagicMock()
    mock_client.text_to_speech.convert.return_value = SimpleNamespace(audios=[encoded])

    audio_bytes, meta = synthesize_opus_explainer(
        script_text="नमस्ते students! आज हम recursion और base case को समझेंगे।",
        chapter_id="ch-1",
        client=mock_client,
    )

    assert audio_bytes == raw_opus_payload
    assert meta.codec == "opus"
    assert meta.sampleRate == 16000
    assert meta.audioUrl == "/api/chapters/ch-1/audio.opus"
    assert meta.sizeBytes == len(raw_opus_payload)

    call_kwargs = mock_client.text_to_speech.convert.call_args.kwargs
    assert call_kwargs["model"] == "bulbul:v4-flash"
    assert call_kwargs["speaker"] == "ishita_hi_edtech"
    assert call_kwargs["speech_sample_rate"] == 16000
    assert call_kwargs["output_audio_codec"] == "opus"
    assert call_kwargs["language_code"] == "hi-IN"


def test_transcribe_student_doubt_enforces_50_keyterms_64_char_cap_and_codemix() -> None:
    overlong = "SuperLongSTEMKeytermNameThatMustBeTruncatedAtSixtyFourCharactersMaxLength"
    raw_terms = ["Recursion", "recursion", overlong] + [
        f"stem_term_{i}" for i in range(65)
    ]

    mock_client = MagicMock()
    mock_client.speech_to_text.transcribe.return_value = SimpleNamespace(
        transcript="सर recursion में base case क्यों ज़रूरी है?",
        language_code="hi-IN",
    )

    resp = transcribe_student_doubt(
        audio_bytes=b"fake-webm-bytes",
        filename="doubt.webm",
        content_type="audio/webm",
        locked_terms=raw_terms,
        client=mock_client,
    )

    assert isinstance(resp, TranscribeResponse)
    assert resp.detectedLanguage == "hi-IN"
    assert "recursion" in resp.transcript

    call_kwargs = mock_client.speech_to_text.transcribe.call_args.kwargs
    assert call_kwargs["model"] == "saaras:v4"
    assert call_kwargs["mode"] == "codemix"
    assert call_kwargs["language_code"] == "hi-IN"
    sent_keyterms = call_kwargs["keyterms"]
    assert len(sent_keyterms) == 50
    assert all(len(term) <= 64 for term in sent_keyterms)


def test_transcribe_rejects_empty_and_unsupported_audio_formats() -> None:
    with pytest.raises(SpeechError) as empty_exc:
        transcribe_student_doubt(audio_bytes=b"", filename="empty.webm")
    assert empty_exc.value.error_code == "EMPTY_AUDIO"

    with pytest.raises(SpeechError) as fmt_exc:
        transcribe_student_doubt(
            audio_bytes=b"MZ-executable",
            filename="payload.exe",
            content_type="application/octet-stream",
        )
    assert fmt_exc.value.error_code == "UNSUPPORTED_AUDIO_FORMAT"


def test_bundle_store_persists_hydrates_and_blocks_path_traversal(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundles"
    audio_dir = tmp_path / "audio"

    store1 = ChapterBundleStore(bundle_dir=bundle_dir, audio_dir=audio_dir)
    bundle = _sample_bundle("ch-store-01")
    opus_bytes = b"OggS-audio-content"

    store1.save_audio("ch-store-01", opus_bytes)
    store1.save_bundle(bundle)

    store2 = ChapterBundleStore(bundle_dir=bundle_dir, audio_dir=audio_dir)
    hydrated = store2.hydrate_from_disk()
    assert hydrated == 1

    loaded_bundle = store2.get_bundle("ch-store-01")
    assert loaded_bundle is not None
    assert loaded_bundle.chapterId == "ch-store-01"
    assert store2.load_audio("ch-store-01") == opus_bytes
    assert store2.get_locked_terms("ch-store-01") == [
        "recursion",
        "base case",
        "call stack",
    ]

    with pytest.raises(BundleStoreError) as traversal_exc:
        store2.load_audio("../evil")
    assert traversal_exc.value.error_code == "INVALID_CHAPTER_ID"


def test_tutor_socratic_mode_returns_grounded_hindi_reply_with_citations(
    tmp_path: Path,
) -> None:
    chapter = _sample_ingested_recursion()
    rag = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    rag.index_chapter(chapter, persist_chunks=False)

    mock_client = MagicMock()
    mock_client.chat.completions.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "जब कोई function खुद को call करता है, तो वह recursion कहलाता है। "
                        "क्या आप बता सकते हैं कि infinite loop रोकने के लिए कौन-सी condition ज़रूरी है?"
                    )
                )
            )
        ]
    )

    req = TutorChatRequest(
        chapterId=chapter.chapterId,
        mode="socratic",
        message="recursion base case",
        readingLevel="beginner",
    )
    resp = run_tutor_turn(
        request=req,
        rag_store=rag,
        locked_terms=["recursion", "base case", "call stack"],
        client=mock_client,
    )

    assert isinstance(resp, TutorChatResponse)
    assert resp.lowConfidence is False
    assert resp.teacherNotice is None
    assert len(resp.citations) >= 1
    assert resp.examCoachFeedback is None

    call_kwargs = mock_client.chat.completions.call_args.kwargs
    assert call_kwargs["model"] == "sarvam-105b-conversations"
    assert "reasoning_effort" not in call_kwargs


def test_tutor_out_of_syllabus_triggers_low_confidence_teacher_notice_and_empty_citations(
    tmp_path: Path,
) -> None:
    chapter = _sample_ingested_recursion()
    rag = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    rag.index_chapter(chapter, persist_chunks=False)

    mock_client = MagicMock()
    mock_client.chat.completions.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="यह विषय आपके अपलोड किए गए notes में नहीं है, कृपया teacher से confirm करें।"
                )
            )
        ]
    )

    req = TutorChatRequest(
        chapterId=chapter.chapterId,
        mode="socratic",
        message="Shakespeare Macbeth sonnet analysis",
    )
    resp = run_tutor_turn(request=req, rag_store=rag, client=mock_client)

    assert resp.lowConfidence is True
    assert resp.teacherNotice == TEACHER_NOTICE_BILINGUAL
    assert resp.citations == []


def test_tutor_exam_coach_mode_returns_rubric_and_repairs_broken_json(
    tmp_path: Path,
) -> None:
    chapter = _sample_ingested_recursion()
    rag = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    rag.index_chapter(chapter, persist_chunks=False)

    valid_coach_json = json.dumps(
        {
            "reply": "आपका answer सही दिशा में है, बस call stack शब्द जोड़ें।",
            "scoreOutOf5": 4,
            "usedTerms": ["recursion", "base case"],
            "missingTerms": ["call stack"],
            "hindiFeedback": "उत्तर में call stack और $O(n)$ space complexity भी शामिल करें।",
            "improvedEnglishAnswer": (
                "Recursion occurs when a function calls itself until reaching a base case, "
                "using the call stack to store active frames."
            ),
        },
        ensure_ascii=False,
    )

    mock_client = MagicMock()
    mock_client.chat.completions.side_effect = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{broken json"))]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=valid_coach_json))]
        ),
    ]

    req = TutorChatRequest(
        chapterId=chapter.chapterId,
        mode="exam_coach",
        message="Recursion means a function calls itself until a base case stops it.",
        readingLevel="exam_ready",
    )
    resp = run_tutor_turn(
        request=req,
        rag_store=rag,
        locked_terms=["recursion", "base case", "call stack"],
        client=mock_client,
    )

    assert mock_client.chat.completions.call_count == 2
    assert resp.lowConfidence is False
    assert len(resp.citations) >= 1
    assert resp.examCoachFeedback is not None
    assert 0 <= resp.examCoachFeedback.scoreOutOf5 <= 5
    assert "recursion" in resp.examCoachFeedback.usedTerms
    assert "call stack" in resp.examCoachFeedback.missingTerms
    assert len(resp.examCoachFeedback.hindiFeedback) > 0
    assert len(resp.examCoachFeedback.improvedEnglishAnswer) > 0


def test_api_end_to_end_ingest_then_stream_opus_then_transcribe_and_tutor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rag = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    bundles = ChapterBundleStore(
        bundle_dir=tmp_path / "bundles",
        audio_dir=tmp_path / "audio",
    )

    fake_opus = b"OggS\x00\x02fake-opus-stream"
    pass1_json = json.dumps(
        {
            "glossary": [
                {"term": "recursion", "hindiCue": "आत्म-कॉल", "page": 1},
                {"term": "base case", "hindiCue": "रोकने की शर्त", "page": 1},
                {"term": "call stack", "hindiCue": "कॉल स्टैक", "page": 2},
            ]
        },
        ensure_ascii=False,
    )
    pass2_json = json.dumps(
        {
            "summaryBlocks": [
                {
                    "heading": "Recursion Basics",
                    "codeMixedBody": "जब function खुद को call करता है तो recursion होता है और base case इसे रोकता है।",
                    "sourceCitation": {"section": "1.1 Recursion and Call Stack", "page": 1},
                    "lowConfidence": False,
                },
                {
                    "heading": "Call Stack",
                    "codeMixedBody": "Call stack हर frame को $O(n)$ space में store करता है।",
                    "sourceCitation": {"section": "1.2 Factorial Complexity", "page": 2},
                    "lowConfidence": False,
                },
            ],
            "workedExamples": [
                {
                    "problem": "Compute factorial(3)",
                    "steps": ["3 * factorial(2)", "Base case factorial(1) = 1"],
                    "finalAnswer": "6",
                    "sourceCitation": {"section": "1.2 Factorial Complexity", "page": 2},
                }
            ],
            "quiz": [
                {
                    "question": "Which condition stops recursion?",
                    "bloomLevel": "Remember",
                    "options": ["Base case", "Loop counter", "Pointer", "Register"],
                    "correctIndex": 0,
                    "explanationHindi": "Base case recursion को रोकता है।",
                }
            ],
            "literalComparison": {
                "englishOriginal": "Recursion uses a call stack and a base case.",
                "literalHindiBad": "पुनरावृत्ति एक कॉल ढेर का उपयोग करती है।",
                "bhashaSetuCodeMixed": "Recursion में call stack और base case दोनों होते हैं।",
            },
            "audioScript": "नमस्ते students! आज हम recursion, base case और call stack सीखेंगे।",
        },
        ensure_ascii=False,
    )
    coach_json = json.dumps(
        {
            "reply": "बहुत बढ़िया प्रयास!",
            "scoreOutOf5": 4,
            "usedTerms": ["recursion", "base case"],
            "missingTerms": ["call stack"],
            "hindiFeedback": "कृपया call stack का उल्लेख करें।",
            "improvedEnglishAnswer": "Recursion relies on a base case and call stack.",
        },
        ensure_ascii=False,
    )

    fake_client = MagicMock()
    fake_client.doc_ai.parse.side_effect = RuntimeError("force pymupdf fallback")

    def _chat_side_effect(**kwargs):
        model = kwargs["model"]
        sys_msg = kwargs["messages"][0]["content"]
        if model == "sarvam-105b":
            if "Extract 15 to 30" in sys_msg:
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=pass1_json))])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=pass2_json))])
        if kwargs.get("response_format"):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=coach_json))])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Recursion में function खुद को call करता है। Base case क्यों ज़रूरी है?"
                    )
                )
            ]
        )

    fake_client.chat.completions.side_effect = _chat_side_effect
    fake_client.text_to_speech.convert.return_value = SimpleNamespace(
        audios=[base64.b64encode(fake_opus).decode("ascii")]
    )
    fake_client.speech_to_text.transcribe.return_value = SimpleNamespace(
        transcript="recursion में base case क्या है?",
        language_code="hi-IN",
    )

    monkeypatch.setattr(main_module, "get_rag_store", lambda: rag)
    monkeypatch.setattr(main_module, "get_bundle_store", lambda: bundles)
    monkeypatch.setattr("app.services.generator.get_sarvam_client", lambda: fake_client)
    monkeypatch.setattr("app.services.speech.get_sarvam_client", lambda: fake_client)
    monkeypatch.setattr("app.services.tutor.get_sarvam_client", lambda: fake_client)

    try:
        with TestClient(app) as test_client:
            pdf_bytes = _build_recursion_pdf()
            ingest_resp = test_client.post(
                "/api/chapters/ingest",
                files={"pdf": ("recursion_notes.pdf", pdf_bytes, "application/pdf")},
                data={"subject": "CS", "reading_level": "intermediate"},
            )
            assert ingest_resp.status_code == 200
            bundle = ChapterBundle.model_validate(ingest_resp.json())
            assert bundle.totalBundleBytes < 2_097_152
            assert bundle.audioMeta.sizeBytes == len(fake_opus)

            audio_resp = test_client.get(bundle.audioMeta.audioUrl)
            assert audio_resp.status_code == 200
            assert "audio/ogg" in audio_resp.headers["content-type"]
            assert audio_resp.content == fake_opus

            asr_resp = test_client.post(
                "/api/speech/transcribe",
                files={"audio": ("doubt.webm", b"fake-audio-stream", "audio/webm")},
                data={"chapter_id": bundle.chapterId},
            )
            assert asr_resp.status_code == 200
            asr_parsed = TranscribeResponse.model_validate(asr_resp.json())
            assert "recursion" in asr_parsed.transcript
            sent_keyterms = fake_client.speech_to_text.transcribe.call_args.kwargs["keyterms"]
            assert set(sent_keyterms) == {"recursion", "base case", "call stack"}

            socratic_resp = test_client.post(
                "/api/tutor/chat",
                json={
                    "chapterId": bundle.chapterId,
                    "mode": "socratic",
                    "message": "recursion base case",
                    "readingLevel": "intermediate",
                },
            )
            assert socratic_resp.status_code == 200
            soc_parsed = TutorChatResponse.model_validate(socratic_resp.json())
            assert soc_parsed.examCoachFeedback is None
            assert soc_parsed.lowConfidence is False

            coach_resp = test_client.post(
                "/api/tutor/chat",
                json={
                    "chapterId": bundle.chapterId,
                    "mode": "exam_coach",
                    "message": "Recursion calls itself until base case.",
                    "readingLevel": "exam_ready",
                },
            )
            assert coach_resp.status_code == 200
            coach_parsed = TutorChatResponse.model_validate(coach_resp.json())
            assert coach_parsed.examCoachFeedback is not None
            assert coach_parsed.examCoachFeedback.scoreOutOf5 == 4
    finally:
        reset_rag_store()
        reset_bundle_store()


def test_api_audio_and_tutor_return_404_for_unknown_chapter_and_400_for_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rag = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    bundles = ChapterBundleStore(
        bundle_dir=tmp_path / "bundles",
        audio_dir=tmp_path / "audio",
    )
    monkeypatch.setattr(main_module, "get_rag_store", lambda: rag)
    monkeypatch.setattr(main_module, "get_bundle_store", lambda: bundles)

    test_client = TestClient(app)

    audio_404 = test_client.get("/api/chapters/missing-id/audio.opus")
    assert audio_404.status_code == 404
    assert ErrorResponse.model_validate(audio_404.json()).errorCode == "AUDIO_NOT_FOUND"

    tutor_404 = test_client.post(
        "/api/tutor/chat",
        json={
            "chapterId": "missing-id",
            "mode": "socratic",
            "message": "recursion",
        },
    )
    assert tutor_404.status_code == 404
    assert ErrorResponse.model_validate(tutor_404.json()).errorCode == "CHAPTER_NOT_INDEXED"

    audio_400 = test_client.get("/api/chapters/bad..id/audio.opus")
    assert audio_400.status_code == 400
    assert ErrorResponse.model_validate(audio_400.json()).errorCode == "INVALID_CHAPTER_ID"

    tutor_400 = test_client.post(
        "/api/tutor/chat",
        json={
            "chapterId": "../evil",
            "mode": "socratic",
            "message": "recursion",
        },
    )
    assert tutor_400.status_code == 400
    assert ErrorResponse.model_validate(tutor_400.json()).errorCode == "INVALID_CHAPTER_ID"


def test_api_chunked_oversized_upload_without_content_length_returns_413(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    orig_pdf_mb = settings.MAX_PDF_MB
    orig_audio_mb = settings.MAX_AUDIO_MB
    monkeypatch.setattr(settings, "MAX_PDF_MB", 1)
    monkeypatch.setattr(settings, "MAX_AUDIO_MB", 1)

    boundary = "----BhashaSetuChunkedBoundary"
    oversized_bytes = b"A" * (1024 * 1024 + 512)

    def _multipart_stream(field_name: str, filename: str, content_type: str, extra_fields: dict[str, str]):
        parts: list[bytes] = []
        for k, v in extra_fields.items():
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
            )
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(oversized_bytes)
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        for p in parts:
            yield p

    test_client = TestClient(app)

    ingest_resp = test_client.post(
        "/api/chapters/ingest",
        content=_multipart_stream(
            "pdf",
            "huge.pdf",
            "application/pdf",
            {"subject": "CS", "reading_level": "intermediate"},
        ),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert ingest_resp.status_code == 413
    assert ErrorResponse.model_validate(ingest_resp.json()).errorCode == "PAYLOAD_TOO_LARGE"

    asr_resp = test_client.post(
        "/api/speech/transcribe",
        content=_multipart_stream(
            "audio",
            "huge.webm",
            "audio/webm",
            {"chapter_id": "ch-demo"},
        ),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert asr_resp.status_code == 413
    assert ErrorResponse.model_validate(asr_resp.json()).errorCode == "PAYLOAD_TOO_LARGE"

    assert settings.MAX_PDF_MB == 1 and orig_pdf_mb >= 1 and orig_audio_mb >= 1
