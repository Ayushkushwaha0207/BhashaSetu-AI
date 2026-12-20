# Regional Hindi Accent ASR Benchmark Log (`saaras:v4` `codemix`)

## Evaluation Protocol
- **Objective:** Verify that `saaras:v4` in `codemix` mode (with chapter-locked `keyterms` capped at `<= 50` terms, `<= 64` chars each) accurately transcribes spoken Hindi doubts while preserving Latin English STEM terminology across regional accents.
- **Target Sample:** 5–8 short voice clips (10–25s each, `.webm` / `.wav`) recorded by learners with regional Hindi accents (**Uttar Pradesh, Bihar, Rajasthan, Madhya Pradesh, Haryana**), asking real CS and Physics doubts.
- **Metrics:**
  - **WER (Word Error Rate):** Normalized Levenshtein word edit distance against the human reference transcript.
  - **STEM Keyterm Retention (%):** Fraction of expected Latin English STEM terms accurately preserved in the transcript.
- **Command to Populate:**
  ```bash
  cd backend
  python scripts/benchmark_asr_accents.py --manifest ../evaluation/accent_manifest.json --out ../evaluation/accent_test_log.md
  ```

---

## Benchmark Results

| Clip ID | Region/Accent | Expected Terms | WER | Keyterm Retention | Missed Terms |
| --- | --- | --- | ---: | ---: | --- |
| _Pending live clips_ | UP / Bihar / Rajasthan / MP / Haryana | recursion, base case, call stack, torque, momentum | - | - | - |
