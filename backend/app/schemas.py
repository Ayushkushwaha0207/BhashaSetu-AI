"""Frozen Pydantic v2 API contract for BhashaSetu AI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ReadingLevel = Literal["beginner", "intermediate", "exam_ready"]
SubjectType = Literal["CS", "Physics"]
BloomLevel = Literal["Remember", "Understand", "Apply"]
TutorMode = Literal["socratic", "exam_coach"]


class SourceCitation(BaseModel):
    """Reference to the textbook section and 1-based page number."""

    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)


class GlossaryItem(BaseModel):
    """Locked Latin-English STEM term paired with a Devanagari Hindi cue."""

    term: str = Field(..., min_length=1, max_length=64)
    hindiCue: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)


class SummaryBlock(BaseModel):
    """Code-mixed concept block grounded in a chapter section."""

    heading: str = Field(..., min_length=1)
    codeMixedBody: str = Field(..., min_length=1)
    sourceCitation: SourceCitation
    lowConfidence: bool = False


class WorkedExample(BaseModel):
    """Step-by-step worked example supporting KaTeX and fenced code blocks."""

    problem: str = Field(..., min_length=1)
    steps: list[str] = Field(..., min_length=1)
    finalAnswer: str = Field(..., min_length=1)
    sourceCitation: SourceCitation


class QuizQuestion(BaseModel):
    """Bloom-tagged multiple-choice question with Hindi explanation."""

    question: str = Field(..., min_length=1)
    bloomLevel: BloomLevel
    options: list[str] = Field(..., min_length=2, max_length=6)
    correctIndex: int = Field(..., ge=0)
    explanationHindi: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_correct_index_in_bounds(self) -> QuizQuestion:
        """Ensure ``correctIndex`` points to an existing entry in ``options``."""
        if self.correctIndex >= len(self.options):
            raise ValueError("correctIndex must be less than len(options)")
        return self


class LiteralComparison(BaseModel):
    """Side-by-side comparison showing why locked English terms outperform literal translation."""

    englishOriginal: str = Field(..., min_length=1)
    literalHindiBad: str = Field(..., min_length=1)
    bhashaSetuCodeMixed: str = Field(..., min_length=1)


class AudioMeta(BaseModel):
    """Metadata for the offline-cached Opus audio narration asset."""

    codec: Literal["opus"] = "opus"
    sampleRate: Literal[16000, 24000] = 16000
    durationSec: int = Field(..., ge=1)
    audioUrl: str = Field(..., min_length=1)
    sizeBytes: int = Field(..., ge=1)


class ChapterBundle(BaseModel):
    """Self-contained bilingual study bundle cached offline in IndexedDB (< 2 MB budget)."""

    chapterId: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    subject: SubjectType
    readingLevel: ReadingLevel
    lockedGlossary: list[GlossaryItem]
    summaryBlocks: list[SummaryBlock]
    workedExamples: list[WorkedExample]
    quiz: list[QuizQuestion]
    literalComparison: LiteralComparison
    audioMeta: AudioMeta
    totalBundleBytes: int = Field(..., ge=1)


class TranscribeResponse(BaseModel):
    """Speech-to-text transcription response."""

    transcript: str
    detectedLanguage: str = "hi-IN"


class ChatTurn(BaseModel):
    """Single historical turn in a tutoring conversation."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class TutorChatRequest(BaseModel):
    """Zero-PII tutoring chat request payload."""

    model_config = ConfigDict(extra="forbid")

    chapterId: str = Field(..., min_length=1)
    mode: TutorMode
    message: str = Field(..., min_length=1, max_length=2000)
    readingLevel: ReadingLevel = "intermediate"
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class ExamCoachFeedback(BaseModel):
    """Structured rubric evaluation returned when ``mode == 'exam_coach'``."""

    scoreOutOf5: int = Field(..., ge=0, le=5)
    usedTerms: list[str]
    missingTerms: list[str]
    hindiFeedback: str = Field(..., min_length=1)
    improvedEnglishAnswer: str = Field(..., min_length=1)


class TutorChatResponse(BaseModel):
    """Grounded bilingual tutor reply with optional teacher notice and rubric feedback."""

    reply: str = Field(..., min_length=1)
    citations: list[SourceCitation] = Field(default_factory=list)
    lowConfidence: bool
    teacherNotice: str | None = None
    examCoachFeedback: ExamCoachFeedback | None = None


class ErrorResponse(BaseModel):
    """Uniform Zero-PII error envelope returned across all error handlers."""

    errorCode: str
    message: str
    requestId: str | None = None


class HealthResponse(BaseModel):
    """Service liveness and non-secret configuration status response."""

    status: Literal["ok"] = "ok"
    service: str = "bhashasetu-ai-backend"
    version: str = "0.1.0"
    environment: str
    sarvamKeyConfigured: bool
