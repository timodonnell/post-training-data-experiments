# Diverse descriptions for BixBench artifact-completion RL data

The original 5,000 training tasks reduce to six instruction templates after
normalizing file paths and numbers. This variant gives every training task a new
model-written description while preserving its executable problem. DeepSeek V4.1
Flash wrote all 5,000 descriptions; GLM 5.3 independently reviewed each accepted
rewrite. The orchestration code does not write or manually edit task descriptions.

| Check | Original training set | Diverse-description variant |
| --- | ---: | ---: |
| Training tasks | 5,000 | 5,000 |
| Distinct normalized descriptions | 6 | 5,000 |
| Distinct normalized first 12 words | 6 | 4,711 |
| Largest group sharing the first 12 words | 834 | 8 |
| Median nearest-neighbor wording similarity | 1.000 | 0.239 |
| 95th-percentile nearest-neighbor wording similarity | 1.000 | 0.423 |
| Highest nearest-neighbor wording similarity | 1.000 | 0.686 |
| Median description length, normalized words | 112 | 118 |

All 5,000 rewrites passed GLM's semantic-equivalence and substantial-rewording
review. Packaging checked every description against the exact saved DeepSeek
response and checked every executable contract against the original TaskSpec.
Independent answer checks passed on all 5,000 fixtures. DeepSeek then solved a
fixed, balanced sample of **60/60** rewritten training tasks in the real shell-agent
harness, saving the correct artifact and stopping normally on all 60. This is
sampled solvability evidence. A subsequent uniform random sample also passed
**100/100**, with correct artifacts and clean stops (details below). Neither
model has solved all 5,000 rewrites, and
no RL training or BixBench transfer evaluation has run.

## Method and authorship

The baseline is
[`timodonnell/taskforge-artifact-completion` at `8c031fe9f495fd251b2f25c83a8c04c0f6163542`](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/tree/8c031fe9f495fd251b2f25c83a8c04c0f6163542).
Its six generators, inputs, reference programs and graders were already frozen
and validated. The [original experiment](../2026-12-02-taskforge-artifact-completion/README.md)
documents their Taskforge generation.

1. DeepSeek (`deepseek/deepseek-v4.1-flash-1017`) designed 120 presentation briefs
   varying request framing, information order, opening, voice and document shape.
2. DeepSeek received each original instruction and an assigned brief, and wrote
   a complete replacement. It received no expected answer or reference solution.
3. GLM (`z-ai/glm-5.3`) compared the original and replacement in a separate request.
   It checked the calculation, filters, ties, paths, schemas, escaping, initial
   state and optional context, as well as whether the wording changed substantially.
4. Rejections returned to DeepSeek with the concrete review findings. The original
   instructions remained authoritative. No rejected text was repaired by the
   orchestrator. Accepted descriptions were copied verbatim from model responses.
5. Packaging changed the task ID, source metadata, description and a descriptive
   tag. Every other TaskSpec field remained identical, including tools, input
   resources, environment, output paths and private grader. Reference programs
   and expected answers remained identical. The original six calibration and 60
   evaluation tasks were copied byte-for-byte.

This pass uses Taskforge's structured-output client and the existing Taskforge
experiment's transport, verifier and RolloutEngine harness. It adds a description
stage to already-built tasks; it does not rerun Taskforge's generator-authoring
stage or claim a new Atlas admission decision. [prompts.py](prompts.py) contains
all orchestration prompts; [orchestrate.py](orchestrate.py) contains generation,
review, repair and resumable acceptance logic.

The first 36-task pilot passed review after repairs. The first full pass accepted
4,830 descriptions. The remaining 170 were retried individually, primarily after
batch responses duplicated or mismatched task IDs. Two reviews were cut off by
an output limit. Repeated semantic failures included turning required submission
into an optional action and turning presentation guidance into an extra deliverable.
Individual repair requests prioritize the original contract over stylistic guidance.
All rejected attempts and repairs remain in the provenance archive.

## Validation and limits

[analyze.py](analyze.py) lowercases text, replaces actual input/output paths and
digit sequences, strips punctuation and collapses whitespace. It reports exact
text and opening counts, then finds each task's closest other task using word
2–4-gram TF-IDF cosine similarity. These are lexical-diversity measurements;
they do not demonstrate new skills or independent problem families. None of the
5,000 rewrites has nearest-neighbor similarity at or above the diagnostic 0.92
threshold. The unchanged paths, schemas and calculations necessarily retain
some common wording.

[package.py](package.py) validates TaskSpec schemas, frozen executable fields,
independent answers and exact model authorship. It reuses the baseline's full
Docker reference evidence because those executable components are unchanged;
it does not claim 5,000 new Docker solver runs.
The initial [evaluate_sample.py](evaluate_sample.py) run used the first 60 tasks in
a family-interleaved order with ten per family. `source_tasks()` sorts family
names and shuffles each family with Python `random.Random(20261203)`, using the
pinned Parquet input order. The sample was chosen without filtering on solver
success. The solver used fresh contexts with no authoring history, but it was
the same model that wrote the descriptions; other solvers may perform differently.
GLM review is an additional model-based check, not a proof that every description
is unambiguous.

This variant contains the same 5,000 underlying training fixtures as the baseline.
Use it as a replacement training set; combining both releases does not yield
10,000 independent problems. The six computational templates and small answer
spaces remain. Artifact reward still does not penalize continued looping after
a correct write. The held-out tasks retain their original wording.

## Random 100-task validation — 2026-12-04

DeepSeek V4.1 Flash solved **100/100** uniformly sampled training tasks, saved the
correct answer artifact and stopped normally in every attempt. The sample was
chosen before execution with `random.Random(20261204).sample(population, 100)`
over the published `taskspec/train.jsonl` order, without replacement. The input
SHA-256 was `0a93ddafb4c942bf52dae25a21c63c38a4760d9df4027a6a6d502e3852f90897`.
All 100 attempts were fresh; two selected tasks overlap the earlier balanced
60-task sample. Across both samples, 158 distinct training tasks have now been
solved by DeepSeek.

| Family | Correct artifact and clean stop |
| --- | ---: |
| Deliver an existing result | 16/16 |
| Filtered aggregation | 8/8 |
| Finish despite optional diagnostics | 21/21 |
| Quoted paths | 20/20 |
| Recover a script | 16/16 |
| Replace stale output | 19/19 |
| Total | 100/100 |

The solver was `deepseek/deepseek-v4.1-flash-1017` through OpenRouter, with the
same frozen RolloutEngine shell harness and task graders as the earlier run:
temperature 0, reasoning enabled, 16 turns, a 16,384-token output budget and a
420-second attempt timeout. Eight attempts ran concurrently. No failures were
retried or excluded. OpenRouter reported $0.05225 in model usage.

[Browse selection, configuration, scores and full traces in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fexperiments%2Fpost-training-data-experiments%2Fbixbench-description-diversity%2Frandom-100-2026-12-04)
(Marina login required). CLI location: `s3://marin-us-east-02a/experiments/post-training-data-experiments/bixbench-description-diversity/random-100-2026-12-04`.
The archive contains six checksum-verified files, including `selection-100.json`,
`solver-validation-100.json` and `traces.jsonl.gz`. This supports sampled
solvability of the rewritten training set; it does not prove that all 5,000
instructions are unambiguous or measure RL gains on BixBench.

## Release and provenance

[The Hugging Face release](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/tree/2c3f0114edf9a5d4bae9bc00bc720f24137211dd)
updates the original dataset at revision `2c3f0114edf9a5d4bae9bc00bc720f24137211dd`.
The original wording remains available at the baseline revision above. All 39
release files were downloaded and checked against the local SHA-256 manifest.

[Browse the complete release in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fexperiments%2Fpost-training-data-experiments%2Fbixbench-description-diversity%2F2026-12-03-v1)
(Marina login required). CLI location:
`s3://marin-us-east-02a/experiments/post-training-data-experiments/bixbench-description-diversity/2026-12-03-v1`.
The verified upload contains 39 files (92,594,663 bytes).

[dataset.json](dataset.json) records the release location and checksum. The package
contains TaskSpec JSONL, Parquet rows, cases, baseline generator programs, lineage,
per-task model provenance, the 120 presentation briefs and all request/response
records including rejected attempts. `metadata/model-exchanges.jsonl.gz` stores
planner, author and reviewer exchanges. `metadata/solver-exchanges.jsonl.gz` stores
the 60 solver traces. API credentials and authorization headers are excluded.

The initial Hugging Face HTTP 403 came from a token scoped to unrelated MarinFold
resources. Publication succeeded on 2026-12-04 with an existing token scoped to
the dataset owner's repositories, selected only for the upload process.
[Marin PR #12829](https://github.com/marin-community/marin/pull/12829) tracks
Pending intake in Ben's Atlas. This variant has not been admitted for training.

## Reproduce

Use a Marin checkout at `4aab2cff9e0a7d105928ba0bdc575ee5c43c6610`, Python 3.12,
and Docker. Follow the original experiment's runtime setup. This analysis also
uses `scikit-learn==1.8.0` and `python-dotenv==1.2.2` in that environment.
From the root of `post-training-data-experiments`:

```bash
EXPERIMENT_DIR="$PWD/experiments/2026-12-03-bixbench-description-diversity"
BASELINE_DIR="$PWD/experiments/2026-12-02-taskforge-artifact-completion"
MARIN_CHECKOUT=/path/to/pinned/marin
hf download timodonnell/taskforge-artifact-completion --type dataset \
  --revision 8c031fe9f495fd251b2f25c83a8c04c0f6163542 \
  --local-dir "$BASELINE_DIR/.hf-verify-training"

# Set OPENROUTER_API_KEY in the environment; do not put it in source files.
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/orchestrate.py" \
  generate --limit 36 --concurrency 6
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/orchestrate.py" \
  generate --concurrency 24
# Resume unaccepted tasks individually when batch bookkeeping or review fails.
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/orchestrate.py" \
  generate --batch-size 1 --concurrency 24
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/analyze.py"
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/package.py" \
  --output "$EXPERIMENT_DIR/release"
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/evaluate_sample.py" \
  --release "$EXPERIMENT_DIR/release" --limit 60 --concurrency 8
# Uniform random validation uses the exact published wording, independent of regeneration.
hf download timodonnell/taskforge-artifact-completion --type dataset \
  --revision 2c3f0114edf9a5d4bae9bc00bc720f24137211dd \
  --local-dir "$EXPERIMENT_DIR/download/20261204"
sha256sum "$EXPERIMENT_DIR/download/20261204/taskspec/train.jsonl"
# Expected: 0a93ddafb4c942bf52dae25a21c63c38a4760d9df4027a6a6d502e3852f90897
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/evaluate_sample.py" \
  --release "$EXPERIMENT_DIR/download/20261204" --limit 100 --seed 20261204 --concurrency 8 \
  --output-root "$EXPERIMENT_DIR/run/random-100-20261204"
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/provenance.py" \
  "$EXPERIMENT_DIR/release"
```

Generation resumes accepted tasks from `run/records/` and keeps model requests
under `run/author/`, `run/review/` and `run/planner/`. A fresh run may produce
different wording. Exact released wording is recovered from the saved model
responses and checksummed dataset, not by assuming deterministic API generation.
The local raw directories and packaged data are ignored by Git.
