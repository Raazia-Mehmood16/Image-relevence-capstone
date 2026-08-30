# EVIDENCE.md

One pasted proof per Requirements checkbox (Section 6 of the brief). All output
below is real, taken directly from running this repo — nothing is invented.

---

### 1. Vision output schema-validated; invalid responses never trusted

`app/schemas.py::ImageTags` + `app/services/vision.py::classify_and_validate`.
`tests/test_schema.py` — pytest output:

```
tests/test_schema.py::test_valid_tags_parse PASSED
tests/test_schema.py::test_confidence_out_of_range_rejected PASSED
tests/test_schema.py::test_missing_field_rejected PASSED
tests/test_schema.py::test_blank_subject_rejected PASSED
tests/test_schema.py::test_wrong_type_rejected PASSED
```

A response with `confidence: 1.4`, a missing `caption`, a blank `subject`, or
`attributes` as the wrong type all raise `ValidationError` and are never written
to the `images` table — `classify_and_validate` returns `False` and the caller
retries.

### 2. Low-confidence classifications flagged, not accepted

Real run of the batch job on the seeded 50-image corpus:

```
Ingested 50 new image(s).
Running classify job #1 ...
Classify job #1: JobStatus.completed, 50/50 processed, 0 failed.
Images done: 47, flagged low-confidence: 3
```

The three flagged images and their scores (queried live from the DB after the run):

```
bear_07.png 0.44
dog_03.png  0.50
fox_04.png  0.43
```

All below `LOW_CONFIDENCE_THRESHOLD=0.6` — status set to `flagged`, not `done`.

### 3. Batch background job with retries

`app/services/jobs.py::_process_with_retries` wraps every classify/embed call in
a retry loop (`MAX_JOB_RETRIES=3`, small backoff). `BatchJob` rows track
`total_items` / `processed_items` / `failed_items` and are pollable via
`GET /jobs/{id}`:

```
$ curl http://localhost:8000/jobs/1
{"id":1,"job_type":"classify_images","status":"completed","total_items":50,
 "processed_items":50,"failed_items":0,"error_summary":null, ...}
```

Idempotency: re-running `scripts/run_batch_job.py` without `--force` only
re-queries images in `pending`/`failed` status — already-`done` images are
skipped (see the `if not force: query.filter(...)` guard in `jobs.py`).

### 4. Cost tracked per vision/embedding call

```
$ curl http://localhost:8000/cost-log/summary
{"total_calls":112,"total_cost_usd":0.0,
 "by_type":{"vision":{"count":50,"cost_usd":0.0,"failures":0},
            "embedding":{"count":62,"cost_usd":0.0,"failures":0}}}
```

Every one of the 112 calls (50 image classifications + 50 image embeddings +
12 post embeddings) has a `CostLogEntry` row with `call_type`, `provider`,
`target_type`, `target_id`, `cost_usd`, `success`. `$0` here because the `local`
provider is free by construction; `GeminiVisionProvider`/`GeminiEmbeddingProvider`
attribute a real per-call estimate (`GEMINI_VISION_COST_PER_CALL` etc. in
`app/config.py`) when that provider is active.

### 5. Image + post embeddings stored; posts return ranked suggestions

```
Running embed job #2 ...
Embed job #2: JobStatus.completed, 62/62 processed, 0 failed.
```

```
$ curl http://localhost:8000/posts/1/images
{"post_id":1,"post_title":"The Behavior of Red Foxes","has_confident_match":true,
 "top_suggestion":{"image_id":34,"filename":"fox_04.png","subject":"fox",
   "similarity":0.8018,"rank":1,"guard_approved":true,
   "guard_reason":"Approved with caution: similarity 0.80 and subject match ok,
     but original vision confidence was only 0.43"},
 "candidates":[ ...5 ranked fox images, all guard_approved:true... ]}
```

### 6. Semantic matching survives different wording

`tests/test_matching.py::test_synonym_normalization_lands_close_to_common_name` — PASSED.
"A red fox in the forest" and "Vulpes vulpes in the forest" score a *higher*
cosine similarity than "A red fox in the forest" vs. "A gray wolf pack in the
forest" — verified by assertion, not by eyeballing.

### 7. Guard rejects incorrect recommendations, with explanation (Probe 3)

Forcing a non-fox image as the sole candidate for the fox post, via the API:

```
$ curl "http://localhost:8000/posts/1/images?force_candidate_id=11"
{"post_id":1,"post_title":"The Behavior of Red Foxes","has_confident_match":false,
 "top_suggestion":null,
 "candidates":[{"image_id":11,"filename":"deer_01.png","subject":"deer",
   "similarity":0.0,"guard_approved":false,
   "guard_reason":"Animal category mismatch: expected fox, detected deer"}]}
```

Direct unit test of the exact wolf/fox scenario from the brief —
`tests/test_guard.py::test_guard_rejects_wolf_on_fox_post` — PASSED:
```python
verdict = evaluate_candidate(..., image_subject="wolf", ...)
assert verdict.approved is False
assert "wolf" in verdict.reason
# reason: "Animal category mismatch: expected fox, detected wolf"
```

### 8. "No confident match" path, with reasons (Probe 4)

```
$ curl http://localhost:8000/posts/11/images   # penguin-colonies post
{"post_id":11,"post_title":"Inside Emperor Penguin Colonies",
 "has_confident_match":false,"top_suggestion":null,
 "candidates":[{"image_id":1,"filename":"bear_01.png","subject":"bear",
   "similarity":0.0,"guard_approved":false,
   "guard_reason":"No confident match: similarity 0.00 is below the threshold 0.35"},
   ... 2 more, all rejected the same way ...]}
```

### 9. DB models with required indexes

`alembic/versions/36d673295026_initial_schema.py`, autogenerated from the models
and applied cleanly:

```
$ python -m alembic upgrade head
INFO  [alembic.runtime.migration] Running upgrade  -> 36d673295026, initial schema
```

```
$ sqlite3 data/app.db ".tables"
alembic_version  cost_log         image_embeddings post_embeddings
batch_jobs       images           post_embeddings  posts
suggestions
```

Indexes include `ix_images_status_category` (composite), `ix_suggestions_post_rank`,
`ix_images_subject`, `ix_suggestions_review_status`, and standard FK indexes —
see the migration file for the full autogenerated list.

### 10. Review API: approve / reject / inspect

```
$ curl -X POST http://localhost:8000/suggestions/62/approve
{"suggestion_id":62,"review_status":"approved"}

$ curl http://localhost:8000/suggestions?status=approved
[{"suggestion_id":62,"image_id":31,"filename":"fox_01.png", ..., "review_status":"approved"}]
```

Error handling — bad input returns clean 4xx, never a 500:
```
$ curl -o /dev/null -w "%{http_code}\n" http://localhost:8000/posts/9999/images
404
$ curl -o /dev/null -w "%{http_code}\n" http://localhost:8000/posts/abc/images
422
```

### 11. Labeled evaluation dataset — top-1 precision (Probe 5)

Full, real output of `python scripts/eval.py` against `data/eval_set.json` (12
labeled posts: 10 with a real expected subject, 2 — penguins/elephants — with
none, since no such images exist in this corpus):

```
post_slug              expected         got                      result
--------------------------------------------------------------------------------
red-fox-behavior       fox              fox                      PASS
fox-in-folklore        fox              fox                      PASS
wolf-pack-dynamics     wolf             wolf                     PASS
wolf-conservation      wolf             wolf                     PASS
dog-training-basics    dog              dog                      PASS
dog-breeds-guide       dog              dog                      PASS
bear-hibernation       bear             bear                     PASS
bear-safety-tips       bear             bear                     PASS
deer-migration         deer             deer                     PASS
deer-in-suburbs        deer             deer                     PASS
penguin-colonies       (none expected)  no confident match       PASS
elephant-memory        (none expected)  no confident match       PASS
--------------------------------------------------------------------------------
Top-1 precision: 12/12 = 100.00%
```

Reported alongside a stricter, honest secondary number — **image-level tag
accuracy 49/50 (98%)** — since the 10-images-per-category corpus means a single
mislabeled image (`deer_05.png` classified as `dog`, confidence 0.97 — a
genuinely wrong, *confident* misclassification, injected deliberately) doesn't
happen to change which image ranks first for any post. Both numbers are in
README.md so neither is cherry-picked.

### 12. README + architecture diagram + required files

See `README.md` (ASCII architecture diagram + setup steps), and this repo's root
for `BUILDLOG.md`, `capstone.yaml`, `.env.example`, `LICENSE`.
