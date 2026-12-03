# Taskforge artifact completion

Can a small generated suite reproduce missing answer files and poor stopping
behavior, and provide a useful basis for an RL curriculum?

Taskforge's staged SDK fits this experiment: it supports model-authored build
programs, file outputs, private script graders, revision feedback, and seeded
builds. Its current agentic `generate_tasks` workflow rejects these file-output
and script-grader contracts. We used six fixed capability briefs and custom
validity review, without filtering tasks by solver performance.

DeepSeek V4.1 Flash authored six new generators via OpenRouter. We validated six
calibration cases and 60 evaluation cases, then ran one attempt per model on
every evaluation task.

| Model | Correct artifact | Correct artifact and normal stop |
| --- | ---: | ---: |
| Mochi SFT step 400407 | 53/60 (88.3%) | 40/60 (66.7%) |
| DeepSeek V4.1 Flash | 60/60 (100%) | 60/60 (100%) |

Five Mochi failures stranded valid tool calls inside unclosed reasoning; two
repeated commands without submitting. Thirteen additional episodes produced
correct files but continued until the turn cap. Replaying three stranded write
programs in fresh fixtures passed all three. The largest Mochi prompt was 4,190
tokens against a 131,072-token limit. These results motivate training executable
action boundaries, answer submission, recovery from repeated actions, and clean
termination. Artifact-only reward does not penalize the post-success loops.

## Training expansion (2026-12-03)

The current release adds **5,000 training environments** while preserving all
66 original diagnostic instances. `build_training.py` uses Taskforge’s staged
coordinator to reuse the six DeepSeek-authored programs with new seeds, validate
every reference in Docker, and reject invalid submissions. No model calls or
solver-performance filtering are used for the expansion. See
`training-summary.json` for family counts, hashes, uniqueness and answer diversity,
and `training-integration.json` for complete rollout/private-grader checks.

This adds instances of six templates, not 5,000 distinct task designs. All
training fixtures are distinct from one another and from the held-out fixtures.
The small answer spaces in quoted-text and distinct-count tasks remain a limit.
Artifact-only reward still does not penalize post-success loops; track normal
termination separately during RL. No RL run has been launched.

## Contents

- `build.py`, `build_training.py`, `client.py`, `briefs.py`, `programs/`: Taskforge authoring and generation.
- `support.py`, `validation.py`, `grader.py`, `controls.py`: task assembly,
  independent answers, reference execution, and invalid-submission controls.
- `evaluate.py`, `counterfactual.py`, `failure_evidence.py`: paired evaluation and diagnostics.
- `dataset.py`, `dataset_card.md`, `dataset.json`: Hugging Face export, fetch,
  validation, dataset documentation, and an immutable release pin.
- `analysis.ipynb`, `results-summary.json`, `results.csv`, `paired-results.csv`,
  `turn-metrics.csv`: executed analysis and compact results.
- `validation-summary.json`, `failure-summary.json`, `reproducibility.json`,
  `counterfactual-summary.json`: compact evidence used by the notebook.
- `manifest.json`, `serving-runtime.json`, `evaluation-config.json`: source,
  model, parser, and execution identities.

The original raw evidence is preserved locally under `evaluation/`, `authoring/`,
`taskforge/`, `failure-evidence/`, and `counterfactual/`; these directories are
ignored by Git. `artifacts/original-run.zip` preserves the unmodified original
experiment, including its original code and dependency layout. The local
`report.html` contains expandable paired traces. Large raw evidence and the
full report are not in the public task release.

## Data

The generated tasks are hosted at
[timodonnell/taskforge-artifact-completion](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion).
Use the immutable revision in [`dataset.json`](dataset.json).

The release contains exact TaskSpec JSONL, readable Parquet rows, private
reference cases, the actual generator version for each task, independent
validation, and checksums. All fixtures and verifier resources are embedded in
the TaskSpecs. Keep verifier answers and reference programs outside the policy
workspace. Use the `train` split for RL and hold out the six calibration and
60 evaluation instances. The original evaluation-only release is pinned in
`dataset-evaluation.json`; `dataset.json` pins the expanded release.

## Reproduce

Runtime code depends on a Marin checkout at
`4aab2cff9e0a7d105928ba0bdc575ee5c43c6610`, its workspace dependencies, and Docker.
This repository does not vendor Taskforge or its runtime libraries. From the
root of this repository, set the paths and fetch the frozen tasks:

```bash
EXPERIMENT_DIR="$PWD/experiments/2026-12-02-taskforge-artifact-completion"
MARIN_CHECKOUT=/path/to/marin
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/dataset.py" fetch
```

The fetch verifies the pinned release checksum, every file, TaskSpec/Parquet
identity, independent answers, and exact fixture regeneration for all 5,066 tasks.
It refuses to replace changed local task files. `hf` must be available on PATH.
For a local export, use `dataset.py export --output DIRECTORY` (requires the
original and training workpiece evidence); `dataset.py verify DIRECTORY` rechecks a release.

To regenerate the training set, use a copy without existing training workpieces;
resuming the same command reuses completed Taskforge validation. The 66 original
tasks must be installed first. The build refuses changed generator/support code
when resuming a cohort. No OpenRouter key or inference endpoint is required:

```bash
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/build_training.py" --concurrency 8
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/validate_training.py"
```

`validate_training.py` runs 48 full rollout/private-verifier controls on 12 new
training tasks. Reference execution and six negative checks also run for every
training instance during the build.

Run all 24 original reference/invalid-submission integration controls without model calls:

```bash
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/evaluate.py" --calibration --controls
```

For model evaluation, set `OPENROUTER_API_KEY` in the environment and use the
normal Marin/Iris login for Mochi. The existing endpoint may expire; resolve an
endpoint for the exact checkpoint and record its parser settings before updating
`ENDPOINT` in `evaluate.py`.

```bash
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/evaluate.py"
```

Evaluation reads the frozen TaskSpecs directly and reuses completed attempts.
For a new comparison, use a separate copy of the experiment without its existing
`evaluation/` directory and record the new run identity. The notebook reads only
tracked compact evidence and makes no API calls. With the original raw evidence
present, recompute the tables and full trace report:

```bash
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/analyze.py"
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/package_report.py"
```

`build.py calibrate` and `build.py evaluation` run the original author/build
pipeline using `OPENROUTER_API_KEY`. Use a separate copy for a new generation run:
final programs may differ from versions that built earlier accepted tasks, so a
fresh build is not the frozen published cohort. Exact regeneration uses the
per-task program versions in the dataset release.

## Evaluation contract and limitations

Both models received identical initial messages, Bash tools, temperature 0, and
16,384-token output limits. Each task allowed 16 model turns. Docker used a pinned
Python image, 1 CPU, 256 MiB RAM, disabled container networking, and a separate
private verifier. All 120 primary attempts completed without infrastructure errors.
All 66 reference solutions and 396 negative validation checks behaved as intended.

The solver harness is RolloutEngine ShellHarness with one Bash tool, not the full
Pi/BixBench harness. Mochi used Hermes and the `grug` reasoning parser; historical
BixBench used `grug_multi_think`. The comparator and author were both
`deepseek/deepseek-v4.1-flash-1017`, so author familiarity may favor DeepSeek.
Splits share six templates and most output paths are fixed. The optional log does
not force long-context retention. This is diagnostic evidence, not a BixBench
score, a general model ranking, or proof of RL transfer. No RL training was run.

## Later RL Data Atlas import

`dataset.json` pins the source and release evidence. Parquet rows expose
`task_json`, so an importer can use `TaskSpec.model_validate_json(row["task_json"])`
without reconstructing fixtures or graders. Preserve the source task IDs and split-specific
intended use: `training` for `train`, `evaluation` for the diagnostic splits. The release's independent QC is separate from Atlas
curation admission or sampled assessment.

Marin's current process is documented in
[dataset declarations](https://github.com/marin-community/marin/blob/main/experiments/post_training/task_curation/datasets/README.md)
and [Atlas publication](https://github.com/marin-community/marin/blob/main/docs/references/rl-data-atlas.md).
Registration, curation/assessment, and the explicit Atlas load remain future work.

## Migration record

The experiment was moved into this repository after evaluation. The shared pilot
helpers were made local (`validation.py`, `grader.py`, `controls.py`, and
`briefs.py`), machine-specific credential paths were removed, and evaluation now
loads frozen TaskSpecs without requiring Taskforge's local workpiece cache.
The original evaluated data and raw model outputs are unchanged. The exact
pre-migration implementation is preserved in the local original-run archive.
