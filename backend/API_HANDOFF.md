# BhashaSetu AI — Developer 2 API & Offline PWA Handoff Guide

Welcome to the frontend integration phase! The BhashaSetu AI FastAPI backend is complete, hardened (Zero-PII + `slowapi` rate limiting + security headers), and pre-loaded with 4 real compiled courseware presets under `< 520 KB` each.

---

## 1. Deployment Base URL & Interactive Swagger Docs

Configure the Next.js PWA environment variable in `/frontend/.env.local` (and Vercel project settings):

```env
NEXT_PUBLIC_API_BASE_URL=https://bhashasetu-ai-api.onrender.com
```

*(For local parallel development against `uvicorn app.main:app --reload` inside `backend/`, use `http://127.0.0.1:8000`.)*

- **Interactive Swagger UI:** `${NEXT_PUBLIC_API_BASE_URL}/docs`
- **Machine-Readable OpenAPI Spec:** `${NEXT_PUBLIC_API_BASE_URL}/openapi.json`
- **Liveness Probe:** `${NEXT_PUBLIC_API_BASE_URL}/health`

---

## 2. Frozen Contract Guarantee (`types/contract.ts`)

All request/response types are frozen and verified 1-to-1 against [`backend/app/schemas.py`](app/schemas.py) in [`types/contract.ts`](../types/contract.ts):

- **4 Union Types:** `ReadingLevel`, `SubjectType`, `BloomLevel`, `TutorMode`
- **15 Interfaces:** `SourceCitation`, `GlossaryItem`, `SummaryBlock`, `WorkedExample`, `QuizQuestion`, `LiteralComparison`, `AudioMeta`, `ChapterBundle`, `TranscribeResponse`, `ChatTurn`, `TutorChatRequest`, `ExamCoachFeedback`, `TutorChatResponse`, `ErrorResponse`, `HealthResponse`
- **6 Endpoints (`API_ENDPOINTS`):**
  - `HEALTH`: `/health`
  - `PRESETS`: `/api/chapters/presets`
  - `INGEST`: `/api/chapters/ingest`
  - `CHAPTER_AUDIO(chapterId)`: `/api/chapters/${chapterId}/audio.opus`
  - `TRANSCRIBE`: `/api/speech/transcribe`
  - `TUTOR_CHAT`: `/api/tutor/chat`
- **Constants:**
  - `OFFLINE_BUDGET_BYTES = 2097152` (2 MiB strict offline bundle budget)
  - `MAX_VOICE_RECORDING_SEC = 30` (`saaras:v4` REST duration limit)

---

## 3. Pre-Compiled Verified Presets Ready Today

All 4 presets below are compiled from authentic NPTEL CS and NCERT Physics PDFs (`sarvam_doc_ai` + `embeddinggemma-2` + `sarvam-105b` + `bulbul:v4-flash`), audited (`9/9` checks), and bundled well below `2,097,152` bytes (see [`evaluation/bundle_metrics.json`](../evaluation/bundle_metrics.json)):

| `chapterId` | Subject | Level | JSON Bytes | Opus Bytes | Total Bytes | Budget Used |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `nptel-cs-recursion-beginner` | `CS` | `beginner` | 8,455 | 483,931 | **492,386** (480.8 KB) | 23.48% |
| `nptel-cs-recursion-intermediate` | `CS` | `intermediate` | 10,914 | 514,752 | **525,666** (513.3 KB) | 25.07% |
| `ncert-physics-laws-of-motion-beginner` | `Physics` | `beginner` | 10,951 | 474,743 | **485,694** (474.3 KB) | 23.16% |
| `ncert-physics-laws-of-motion-intermediate` | `Physics` | `intermediate` | 11,108 | 380,093 | **391,201** (382.0 KB) | 18.65% |

---

## 4. Exact cURL Examples for All 6 Endpoints

### 1) `GET /health`
```bash
curl -s "$BASE_URL/health"
```

### 2) `GET /api/chapters/presets` (optional `?reading_level=beginner|intermediate|exam_ready`)
```bash
curl -s "$BASE_URL/api/chapters/presets?reading_level=beginner"
```

### 3) `GET /api/chapters/{chapterId}/audio.opus`
```bash
curl -s -o recursion.opus "$BASE_URL/api/chapters/nptel-cs-recursion-beginner/audio.opus"
```

### 4) `POST /api/chapters/ingest`
```bash
curl -s -X POST "$BASE_URL/api/chapters/ingest" \
  -F "pdf=@chapter.pdf;type=application/pdf" \
  -F "subject=CS" \
  -F "reading_level=intermediate"
```

### 5) `POST /api/speech/transcribe`
```bash
curl -s -X POST "$BASE_URL/api/speech/transcribe" \
  -F "audio=@doubt.webm;type=audio/webm" \
  -F "chapter_id=nptel-cs-recursion-beginner"
```

### 6) `POST /api/tutor/chat` (`socratic` & `exam_coach`)
```bash
# Socratic Tutor mode
curl -s -X POST "$BASE_URL/api/tutor/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "chapterId": "nptel-cs-recursion-beginner",
    "mode": "socratic",
    "message": "recursion में base case क्यों ज़रूरी है?",
    "readingLevel": "beginner",
    "history": []
  }'

# Exam Coach mode
curl -s -X POST "$BASE_URL/api/tutor/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "chapterId": "nptel-cs-recursion-beginner",
    "mode": "exam_coach",
    "message": "Recursion happens when a function calls itself until a base case stops it.",
    "readingLevel": "exam_ready",
    "history": []
  }'
```

---

## 5. Offline PWA Implementation Notes (Critical Gotchas)

1. **Offline Audio Caching (`IndexedDB` / `idb`):**
   - `ChapterBundle` JSON does NOT inline audio bytes. After receiving a `ChapterBundle`, fetch `${BASE_URL}${bundle.audioMeta.audioUrl}` via `fetch(...) -> await response.blob()`.
   - Persist BOTH the `ChapterBundle` JSON and the binary `Blob` (`audio/ogg; codecs=opus`) in IndexedDB keyed by `bundle.chapterId`.
   - Play offline using `const objectUrl = URL.createObjectURL(audioBlob)` and revoke it cleanly on component unmount.
2. **Offline Budget Indicator:**
   - Display `bundle.totalBundleBytes` formatted in KB/MB (e.g., `480.8 KB / 2.0 MB`) to highlight lightweight offline storage for first-generation learners on low-RAM Android devices.
3. **Voice Doubt Recording (`MediaRecorder`):**
   - Strictly stop and auto-submit browser `MediaRecorder` clips at **`MAX_VOICE_RECORDING_SEC` (`30` seconds)** so clips stay within `saaras:v4` REST duration and `MAX_AUDIO_MB` (`5 MB`) bounds.
   - Always pass `chapter_id` in `FormData` so the backend automatically injects that chapter's Latin-locked `lockedGlossary` terms into `saaras:v4`.
4. **Responsible AI Guardrails & Grounding UI:**
   - Whenever `lowConfidence === true` (in `SummaryBlock` or `TutorChatResponse`), render `teacherNotice` inside a prominent yellow warning banner (`"Uncertain from uploaded notes — check with your teacher."`).
   - Render `sourceCitation` (`${citation.section} · Page ${citation.page}`) as clickable verification badges.
   - Surface `bundle.literalComparison` behind a 1-tap **"Literal Translate vs. BhashaSetu"** comparison toggle.
5. **Zero-PII Student Diagnostic State:**
   - Store the student's onboarding reading level (`beginner | intermediate | exam_ready`) strictly in on-device `localStorage` / `IndexedDB`. Never collect or send student names, emails, or phone numbers to the API.

---

## 6. Error Codes, Rate Limits & CORS Coordination

Every error returns uniform JSON matching `ErrorResponse` (`{ errorCode, message, requestId }`):

| HTTP Status | `errorCode` | Meaning & Recommended UI Action |
| --- | --- | --- |
| `400` | `EMPTY_PDF`, `INVALID_PDF_HEADER`, `ENCRYPTED_PDF`, `CORRUPTED_PDF`, `NO_EXTRACTABLE_TEXT`, `EMPTY_AUDIO`, `UNSUPPORTED_AUDIO_FORMAT`, `INVALID_CHAPTER_ID` | Prompt user to select a valid unencrypted PDF or supported audio clip (`.webm`/`.ogg`/`.opus`/`.wav`/`.mp3`). |
| `404` | `CHAPTER_NOT_INDEXED`, `AUDIO_NOT_FOUND` | Refresh presets or re-ingest chapter PDF (e.g., after cold server restart without persisted custom upload). |
| `413` | `PAYLOAD_TOO_LARGE` | File exceeds `10 MB` (PDF) or `5 MB` (audio); inform user to trim/compress. |
| `422` | `VALIDATION_ERROR` | Client payload failed schema validation (check required fields and `extra="forbid"`). |
| `429` | `RATE_LIMIT_EXCEEDED` | Respect `Retry-After` header (`60s`); default limits: `6/min` ingest, `20/min` transcribe, `30/min` tutor. |
| `502` | `UPSTREAM_AUTH_ERROR`, `UPSTREAM_AI_ERROR` | Temporary Sarvam AI upstream issue; surface retry button (already cached IndexedDB chapters remain 100% usable offline!). |

> **Vercel CORS Action Item:** Once your Vercel frontend is deployed, share your live `https://<app>.vercel.app` URL so we can append it to `ALLOWED_ORIGINS` in Render environment variables.
