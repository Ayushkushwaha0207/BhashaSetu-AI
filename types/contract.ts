/**
 * Frozen TypeScript API Contract for BhashaSetu AI.
 *
 * Mirrors `backend/app/schemas.py` 1-to-1 with identical camelCase field names
 * and optionality. Do not modify field names without updating `schemas.py`.
 */

export type ReadingLevel = "beginner" | "intermediate" | "exam_ready";
export type SubjectType = "CS" | "Physics";
export type BloomLevel = "Remember" | "Understand" | "Apply";
export type TutorMode = "socratic" | "exam_coach";

/** Maximum offline IndexedDB storage budget per chapter bundle (2 MiB). */
export const OFFLINE_BUDGET_BYTES = 2 * 1024 * 1024; // 2,097,152 bytes

/** Maximum voice recording duration allowed for speech transcription. */
export const MAX_VOICE_RECORDING_SEC = 30;

/**
 * Frozen backend API routes.
 *
 * @remarks
 * Offline PWA caching note: chapter audio must be fetched from
 * `audioMeta.audioUrl` as a binary `Blob` (`audio/ogg; codecs=opus`) and stored
 * in IndexedDB alongside the `ChapterBundle` JSON payload.
 */
export const API_ENDPOINTS = {
  HEALTH: "/health",
  PRESETS: "/api/chapters/presets",
  INGEST: "/api/chapters/ingest",
  CHAPTER_AUDIO: (chapterId: string) => `/api/chapters/${chapterId}/audio.opus`,
  TRANSCRIBE: "/api/speech/transcribe",
  TUTOR_CHAT: "/api/tutor/chat",
} as const;

export interface SourceCitation {
  section: string;
  page: number;
}

export interface GlossaryItem {
  /** Kept in Latin English; 64-char cap matches Saaras v4 keyterms limit. */
  term: string;
  hindiCue: string;
  page: number;
}

export interface SummaryBlock {
  heading: string;
  /** Devanagari Hindi explanation with locked Latin English STEM terms. */
  codeMixedBody: string;
  sourceCitation: SourceCitation;
  lowConfidence: boolean;
}

export interface WorkedExample {
  problem: string;
  /** Supports KaTeX `$...$` inline math and fenced code blocks. */
  steps: string[];
  finalAnswer: string;
  sourceCitation: SourceCitation;
}

export interface QuizQuestion {
  question: string;
  bloomLevel: BloomLevel;
  options: string[];
  correctIndex: number;
  explanationHindi: string;
}

export interface LiteralComparison {
  englishOriginal: string;
  literalHindiBad: string;
  bhashaSetuCodeMixed: string;
}

/**
 * Metadata for a chapter's offline-cacheable Opus narration track.
 *
 * @remarks
 * Fetch `audioUrl` as a binary `Blob` (`audio/ogg; codecs=opus`) and persist
 * it in IndexedDB alongside the `ChapterBundle` JSON object so playback works
 * completely offline within {@link OFFLINE_BUDGET_BYTES}.
 */
export interface AudioMeta {
  codec: "opus";
  sampleRate: 16000 | 24000;
  durationSec: number;
  /** Route path such as `/api/chapters/{chapterId}/audio.opus`. */
  audioUrl: string;
  sizeBytes: number;
}

/**
 * Complete offline-ready chapter study bundle.
 *
 * @remarks
 * Total offline footprint (JSON + binary `audio/ogg; codecs=opus` `Blob` from
 * `audioMeta.audioUrl` stored together in IndexedDB) must stay below
 * {@link OFFLINE_BUDGET_BYTES} (2,097,152 bytes).
 */
export interface ChapterBundle {
  chapterId: string;
  title: string;
  subject: SubjectType;
  readingLevel: ReadingLevel;
  lockedGlossary: GlossaryItem[];
  summaryBlocks: SummaryBlock[];
  workedExamples: WorkedExample[];
  quiz: QuizQuestion[];
  literalComparison: LiteralComparison;
  audioMeta: AudioMeta;
  /** Must stay < 2,097,152 bytes (`OFFLINE_BUDGET_BYTES`) for offline PWA budget. */
  totalBundleBytes: number;
}

export interface TranscribeResponse {
  transcript: string;
  detectedLanguage: string;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface TutorChatRequest {
  chapterId: string;
  mode: TutorMode;
  message: string;
  readingLevel?: ReadingLevel;
  history?: ChatTurn[];
}

export interface ExamCoachFeedback {
  scoreOutOf5: number;
  usedTerms: string[];
  missingTerms: string[];
  hindiFeedback: string;
  improvedEnglishAnswer: string;
}

export interface TutorChatResponse {
  reply: string;
  citations: SourceCitation[];
  lowConfidence: boolean;
  teacherNotice?: string | null;
  examCoachFeedback?: ExamCoachFeedback | null;
}

export interface ErrorResponse {
  errorCode: string;
  message: string;
  requestId?: string | null;
}

export interface HealthResponse {
  status: "ok";
  service: string;
  version: string;
  environment: string;
  sarvamKeyConfigured: boolean;
}
