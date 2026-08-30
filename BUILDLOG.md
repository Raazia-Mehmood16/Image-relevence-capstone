# BUILDLOG.md

Honest log of where AI (Claude) helped building this capstone, where it fell
short or needed correction, and what a human would still need to check before
submitting this for real.

## Where AI helped

- Scaffolded the whole architecture in one pass: FastAPI app, SQLAlchemy models,
  a pluggable vision/embedding provider interface, the batch-job runner, the
  mismatch guard, the eval script, and Alembic migrations.
- Wrote the `local` provider's deterministic noise model (the 10%-low-confidence /
  4%-mislabel injection) so the eval set wouldn't trivially report 100% image-level
  accuracy — deliberately building in "something real to catch" rather than a
  suspiciously perfect demo.
- Wrote and ran the full test suite (13 tests across schema validation, the
  guard's three decision branches, and embedding/similarity behavior).

## Where it needed correcting (real issue found during the build, not invented)

- The first version of `detect_subject_in_text` did exact token matching, so a
  post titled "The Behavior of Red **Foxes**" (plural) failed to detect "fox" as
  the expected subject — a real test failure:
  ```
  tests/test_matching.py::test_detect_subject_in_text FAILED
  AssertionError: assert None == 'fox'
  ```
  Fixed by allowing a short suffix (`tok.startswith(subject) and len(tok) -
  len(subject) <= 2`) so simple plurals match without over-matching unrelated
  words. Re-ran the full pipeline afterward to confirm nothing else changed
  (same 100% eval precision, same guard verdicts).
- A `Config: from_attributes = True` inner class in `app/schemas.py` triggered a
  Pydantic v2 deprecation warning during the test run; switched to
  `model_config = ConfigDict(from_attributes=True)`.

## What a human (you) needs to do before this is a real submission

1. **Replace the synthetic image corpus.** `scripts/seed_corpus.py` currently
   generates simple colored-shape placeholders because this build environment
   had no network access to Unsplash/Pexels. Download ~50 real, licensed animal
   photos across the same 5 categories (or your own categories) and point
   `Image.path` at them instead.
2. **Switch `VISION_PROVIDER`/`EMBEDDING_PROVIDER` to `gemini` or `ollama`** in
   `.env` once real photos are in place, so the vision model is actually looking
   at pixels instead of reading the seeded ground-truth sidecar files. The
   `gemini.py`/`ollama.py` provider code is written and follows each API's
   documented request shape, but was not exercised against a live endpoint in
   this sandbox (no outbound network access to Google/Ollama here) — test it
   yourself with a real `GEMINI_API_KEY` before relying on it.
3. **Re-run `scripts/eval.py` against the real corpus** and paste the new
   number into `README.md` / `EVIDENCE.md` — the 100%/98% numbers in this repo
   right now describe the synthetic demo corpus, not a real photo library.
4. **Read through `app/services/guard.py`** and decide if the similarity
   threshold (0.35) and confidence threshold (0.6) still make sense once
   embeddings come from a real model instead of the bag-of-words stand-in —
   thresholds tuned for one embedding space rarely transfer perfectly to another.
5. Rotate out `.env` before your first commit — it's already gitignored, but
   double check `git status` shows nothing staged from it.

I can explain any 2-3 lines of this code if asked — none of it was pasted in
blind. See README.md's "Limitations" section for the same disclosures in
submission-facing form.
