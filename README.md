# AI Image Understanding & Content Matching Engine

FlyRank Backend Track capstone. Looks at an image library, tags what's actually in
each image, and matches the right image to the right blog post — a red-fox post
gets the red-fox photo, never the wolf. The production-critical piece is the
**mismatch guard**: it refuses a bad match and says why, instead of guessing.

## Architecture

```
Images —(batch job)→ Vision Provider → {subject, category, attributes, caption, confidence}
   |                                          validated against ImageTags schema
   |                                          invalid/low-confidence → retried or flagged
   |
   +→ embed(subject + caption + attributes) → image_vectors (ImageEmbedding)

Posts → embed(title + body) → post_vectors (PostEmbedding)

GET /posts/:id/images
   → cosine similarity rank (post_vector × image_vectors)
   → Mismatch Guard, per candidate:
        1. subject conflict?      → REJECT "category mismatch"
        2. similarity < threshold?→ REJECT "no confident match"
        3. low vision confidence? → APPROVE with caution flag
        4. else                   → APPROVE
   → Suggestion rows (ranked, explained) → Review API (approve / reject)
```

Everything is behind a small provider interface (`app/providers/`) so the same
pipeline runs against three interchangeable backends:

| Provider | Vision | Embeddings | Cost | Setup |
|---|---|---|---|---|
| `local` (**default**) | deterministic, reads seeded ground truth | bag-of-words + synonym table | $0, always | none — this is what makes the repo runnable with zero setup |
| `gemini` | Gemini Flash | `text-embedding-004` | free tier | Google account, `GEMINI_API_KEY` |
| `ollama` | llava / moondream | `all-minilm` | $0 forever | `ollama serve` running locally |

Switch with `VISION_PROVIDER` / `EMBEDDING_PROVIDER` in `.env` — no other code
changes needed. See **Limitations** below for why `local` is the default.

## Setup & run (from a clean machine)

```bash
git clone <your-repo-url>
cd flyrank-capstone-imagerelevance
cp .env.example .env                 # local provider needs no keys at all
pip install -r requirements.txt --break-system-packages

python scripts/seed_corpus.py        # generates the 50-image demo corpus
python -m alembic upgrade head        # applies the real migration (alembic/versions/)
python scripts/seed_posts.py         # seeds 12 posts + data/eval_set.json

python scripts/run_batch_job.py      # classify + embed everything, prints progress
python scripts/eval.py               # prints top-1 precision against the eval set

uvicorn app.main:app --reload --port 8000
```

Then, e.g.:
```bash
curl http://localhost:8000/posts/1/images        # fox post -> fox image, guard-approved
curl -X POST http://localhost:8000/jobs/classify-images
curl http://localhost:8000/cost-log/summary
```

Run the test suite: `pytest tests/ -v` (13 tests: schema validation, the guard's
three decision paths, embedding/similarity behavior).

Optional Postgres instead of SQLite: `docker compose up -d`, then set
`DATABASE_URL=postgresql://flyrank:flyrank@localhost/image_matching` in `.env`.

## Requirements checklist (Section 6 of the brief)

See `EVIDENCE.md` for the pasted proof of every box below.

- [x] Vision output schema-validated; invalid responses never trusted
- [x] Low-confidence classifications flagged, not accepted
- [x] Batch background job with retries
- [x] Cost tracked per vision/embedding call
- [x] Image + post embeddings stored; posts return ranked suggestions
- [x] Semantic matching survives different wording ("red fox" ~ "Vulpes vulpes")
- [x] Guard rejects incorrect recommendations, with explanation
- [x] "No confident match" path, with reasons
- [x] DB models with required indexes (see `alembic/versions/`)
- [x] Review API: approve / reject / inspect
- [x] Labeled eval set measuring top-1 precision
- [x] README + architecture + required files

## Results (from the seeded demo corpus — see EVIDENCE.md for full output)

- **Top-1 precision: 12/12 = 100%** on the 12-post labeled eval set (10 posts
  with a real expected subject, 2 with none — refusing correctly counts as a pass).
- **Image-level tag accuracy: 49/50 = 98%** — a lower, more honest number than the
  post-level precision, because the corpus has 10 images per category, so a single
  mislabel doesn't usually break which image ranks first for a post. Both numbers
  are reported because they answer different questions.
- 3/50 images flagged low-confidence during ingestion (confidence 0.43–0.50);
  the guard still approves them when they're the best match, but tags the
  suggestion "approved with caution" rather than presenting it as a clean hit.
- The forced-candidate probe (`?force_candidate_id=`) reproduces the wolf-on-a-
  fox-post scenario from the brief directly: `Animal category mismatch: expected
  fox, detected <subject>`.

## Limitations (honest, on purpose)

- **The corpus is synthetic.** `scripts/seed_corpus.py` generates simple colored
  shapes with PIL, not real photos — this build environment couldn't reach
  Unsplash/Pexels to download a licensed corpus. The `local` vision provider
  reads a ground-truth sidecar (`*.meta.json`) rather than doing real pixel
  classification, with deliberate injected noise (a mislabel, three low-confidence
  flags) so the guard and eval have something real to catch. **Before submitting,
  swap in a real ~50-image Unsplash/Pexels corpus and set `VISION_PROVIDER=gemini`
  or `ollama`** — the vision/embedding contracts (`app/providers/gemini.py`,
  `ollama.py`) are already written and wired to the same pipeline; nothing else
  changes.
- **Post "subject" detection is keyword-based** (`detect_subject_in_text` in
  `app/providers/local.py`), not a second vision call — reasonable for this
  corpus size, but a real deployment would likely also run posts through the
  vision/NLP model for subject extraction rather than a fixed vocabulary.
- **Single-tenant.** No multi-tenant isolation; out of scope for a 40-image capstone.
- **In-process batch jobs**, not Celery/Redis — documented tradeoff in
  `app/services/jobs.py`; the interface (a `BatchJob` row + retry loop) is built
  so swapping in a real task queue later doesn't require touching the rest of
  the codebase.
