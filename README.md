# BhashaSetu AI

**Offline-First Bilingual STEM Learning Companion for First-Generation Learners** (GHCI 27 Hackathon)

BhashaSetu AI bridges the academic language barrier for first-generation Indian undergraduate STEM students by compiling dense English textbooks into `< 2 MB` offline-first study bundles written in **natural Devanagari Hindi** with **locked Latin English STEM terminology** (`recursion`, `base case`, `momentum`, `impulse`), grounded citations, KaTeX equations, 16 kHz Opus audio micro-lessons, and a dual-mode Socratic / Exam Coach tutor.

---

## Architecture

```mermaid
flowchart LR
    PDF["Textbook PDF (NPTEL / NCERT)"] --> Ingest["Sarvam Vision Doc AI (<=20p batches) + PyMuPDF Fallback"]
    Ingest --> Chunker["Equation & Code-Safe Semantic Chunker"]
    Chunker --> RAG["Hybrid RAG (ChromaDB EmbeddingGemma 2 + BM25 RRF)"]
    Chunker --> Gen["2-Pass Sarvam 105B (Glossary Lock -> Calibrated Module)"]
    Gen --> TTS["Sarvam Bulbul v4 Flash (16kHz Opus Audio)"]
    Gen --> Bundle["<2 MB Offline ChapterBundle + Opus Blob (IndexedDB)"]
    Voice["Student Doubt Voice (<=30s)"] --> ASR["Sarvam Saaras v4 (codemix + 50 Keyterms)"]
    ASR --> Tutor["Sarvam 105B Conversations (Socratic & Exam Coach)"]
    RAG --> Tutor
```

---

## Verified Pre-Compiled Presets (`< 2 MB` Budget)

Compiled from authentic **NPTEL CS** and **NCERT Physics** textbooks and verified via `backend/scripts/audit_presets.py --strict` (`9/9` checks passing; see [`evaluation/bundle_metrics.json`](evaluation/bundle_metrics.json)):

| `chapterId` | Subject | Level | Parser | JSON KB | Opus KB | Total KB | Budget Used |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `nptel-cs-recursion-beginner` | CS | `beginner` | `sarvam_doc_ai` | 8.3 | 472.6 | **480.8 KB** | 23.48% |
| `nptel-cs-recursion-intermediate` | CS | `intermediate` | `sarvam_doc_ai` | 10.7 | 502.7 | **513.3 KB** | 25.07% |
| `ncert-physics-laws-of-motion-beginner` | Physics | `beginner` | `sarvam_doc_ai` | 10.7 | 463.6 | **474.3 KB** | 23.16% |
| `ncert-physics-laws-of-motion-intermediate` | Physics | `intermediate` | `sarvam_doc_ai` | 10.8 | 371.2 | **382.0 KB** | 18.65% |

---

## Live API Endpoints (`types/contract.ts`)

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service liveness & non-secret Sarvam API config status |
| `GET` | `/api/chapters/presets` | List verified `<2 MB` offline preset `ChapterBundle`s |
| `POST` | `/api/chapters/ingest` | Ingest a STEM PDF -> RAG index + bilingual bundle + Opus audio |
| `GET` | `/api/chapters/{chapter_id}/audio.opus` | Stream binary `audio/ogg; codecs=opus` narration for IndexedDB caching |
| `POST` | `/api/speech/transcribe` | Transcribe `hi-IN` code-mixed voice doubts (`saaras:v4`) |
| `POST` | `/api/tutor/chat` | Grounded Socratic tutor & 5-pt Exam Coach (`sarvam-105b-conversations`) |

Frontend & PWA integration details live in [`backend/API_HANDOFF.md`](backend/API_HANDOFF.md) and [`types/contract.ts`](types/contract.ts).

---

## Local Setup & Operational Commands

1. **Create virtual environment & install dependencies:**
   ```powershell
   python -m venv backend/.venv
   .\backend\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```

2. **Configure environment variables:**
   ```powershell
   Copy-Item backend\.env.example backend\.env
   # Set SARVAM_API_KEY in backend/.env
   ```

3. **Run backend tests (Phases 1–7):**
   ```powershell
   cd backend
   pytest tests/ -v
   ```

4. **Start local API server:**
   ```powershell
   cd backend
   uvicorn app.main:app --reload
   ```
   Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

5. **Compile, audit, benchmark & evaluate:**
   ```powershell
   cd backend
   python scripts/compile_presets.py --manifest ../evaluation/presets_manifest.json
   python scripts/audit_presets.py --strict
   python scripts/benchmark_asr_accents.py --manifest ../evaluation/accent_manifest.json --out ../evaluation/accent_test_log.md
   python ../evaluation/analyze_pilot.py --csv ../evaluation/pilot_results.csv
   ```

6. **Deploy via Docker / Render & Run Live Smoke Test:**
   - Render blueprint: [`render.yaml`](render.yaml) + [`backend/Dockerfile`](backend/Dockerfile).
   - Live verification:
     ```powershell
     cd backend
     python scripts/smoke_test_deployed.py --base-url https://your-service.onrender.com --origin https://your-app.vercel.app --run-live-tutor
     ```

---

## Responsible AI & Zero-PII Commitments

- **Zero-PII Architecture:** No endpoint, request schema, database, rate-limit bucket, or log line accepts, stores, or logs student names, emails, phone numbers, raw IP addresses (`blake2b`-hashed keys only), raw audio bytes, or chat text.
- **Grounded Guardrails:** Out-of-syllabus queries trigger `lowConfidence: true`, strip ungrounded citations, and display the bilingual teacher-confirmation notice.
- **Strict Validation & Hardening:** `ConfigDict(extra="forbid")`, upload byte caps (`10 MB` PDF / `5 MB` audio), `slowapi` rate limiting (`429 RATE_LIMIT_EXCEEDED`), and baseline security headers (`X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options`).
