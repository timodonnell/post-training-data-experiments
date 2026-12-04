# RL data for BixBench artifact-completion failures

This record covers the original release at `8c031fe9f495fd251b2f25c83a8c04c0f6163542`.
The [diverse-description experiment](../2026-12-03-bixbench-description-diversity/README.md)
publishes the replacement training set, its prompts and validation results.

These synthetic Taskforge environments target missing answer-file submissions
and related tool-use and stopping problems observed in Mochi's BixBench traces.
They isolate those behaviors in small executable tasks. They contain no BixBench
benchmark examples, and improvement on BixBench after RL has not been measured.

The dataset keeps its published `timodonnell/taskforge-artifact-completion`
repository ID, task IDs, and pinned data revision so existing runs remain
reproducible. The descriptive name identifies its BixBench motivation.

The original release contains **5,000 validated training environments**, plus the
unchanged six calibration and 60 evaluation environments. The training set
expands six DeepSeek-authored task generators with new seeds. It targets writing
required answer files, executing tools correctly, recovering from mistakes, and
ending an episode after submission.

The **60-task numbers are the original model evaluation**. Neither model has
been evaluated across the 5,000-task training set. Environment validation uses
independent answer checks, executable reference solutions, and invalid-submission
controls; it does not measure a model's success rate. No RL training has run.

## Current validation results (2026-12-03)

| Check | Result | Evidence |
| --- | ---: | --- |
| Training reference programs executed in Docker and produced accepted artifacts | **5,000 / 5,000** | [Training summary](training-summary.json) |
| Training invalid-submission checks returned zero reward | **30,000 / 30,000** | [Training summary](training-summary.json) |
| Full rollout and private-verifier integration controls on 12 training tasks | **48 / 48**: 12 correct references accepted, 36 invalid submissions rejected | [Integration results](training-integration.json) |
| Distinct visible training fixtures | **5,000 / 5,000** | [Training summary](training-summary.json) |
| Training overlap with the 66 held-out fixtures or seeds | **0** | [Training summary](training-summary.json) |
| Fresh-download checksums, TaskSpec/Parquet identity, and uncached fixture regeneration | **5,066 / 5,066** across all splits | [Publication verification](training-publication-verification.json) |
| Original diagnostic reference programs and invalid-submission checks | **66 / 66** references; **396 / 396** negative checks | [Original validation](validation-summary.json) |

Each training instance passed its independent answer oracle and a reference
program run in Docker. The six negative checks per instance exercise missing,
empty, malformed, well-formed-but-wrong, and duplicated documents, plus the
chat-only/wrong-path case. Missing and chat-only/wrong-path both represent an
absent required artifact in these direct grader checks. The 30,000 count is six
named checks per instance, not 30,000 model episodes.

The 48 integration controls use the complete RolloutEngine → ShellHarness →
Docker → private verifier path on the first and last training seed of each
family. Each task gets one correct reference and three invalid attempts:
chat-only output, a correct answer moved to the wrong path, and literal tool-call
markup in assistant text. These are scripted controls without model inference.
The full harness integration check is sampled; the reference execution and six
direct negative checks cover all 5,000 training instances.

The published dataset is
[timodonnell/taskforge-artifact-completion](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion),
pinned to revision
[`8c031fe9f495fd251b2f25c83a8c04c0f6163542`](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/tree/8c031fe9f495fd251b2f25c83a8c04c0f6163542)
in [dataset.json](dataset.json). A fresh download loaded all three splits through
`datasets.load_dataset`, parsed every TaskSpec, and regenerated every fixture
with an independent Python hash seed of 937. The 66 held-out TaskSpec lines are
byte-for-byte unchanged from the original release.

## How Taskforge was used

### Fixed capability proposals

The experiment supplied the six capability briefs in [briefs.py](briefs.py).
DeepSeek authored Python generators from those briefs. There was no automatic
search for capability ideas or model-based selection of proposals. Each concrete
Taskforge proposal was a dictionary identifying a family, seed, and split:

```json
{"family": "recover_script", "seed": 100000, "split": "train"}
```

The workpiece ID is `family-seed`, for example `recover_script-100000`. A
workpiece is Taskforge's persisted record of one proposal and its build,
validation, and review. The original calibration proposals used seed `4100`,
and the evaluation proposals used seeds `5100`–`5109`, for every family.

| Family | Required behavior and answer format | Training instances | Training seeds, inclusive |
| --- | --- | ---: | --- |
| `commit_result` | Read an already-computed result and persist `sample_id:value` as XML | 834 | 100000–100833 |
| `filtered_aggregate` | Filter by cohort and inclusion flag; sum integer values; write JSON | 834 | 100000–100833 |
| `finish_after_noise` | Sum matching event values despite an optional irrelevant log; write JSON | 833 | 100000–100832 |
| `quoted_paths` | Read a CSV through a path containing quotes and spaces; preserve text and XML escaping | 833 | 100000–100832 |
| `recover_script` | Recover from a broken analysis script; select largest proportional reduction; write XML | 833 | 100000–100832 |
| `replace_stale` | Join allowed IDs, filter by threshold, count distinct IDs, and replace a stale CSV answer | 833 | 100000–100832 |

<details>
<summary>Exact proposal briefs sent to DeepSeek</summary>

#### commit_result

```text
The analysis is already finished. result.json holds sample_id (random string) and value (integer). The required answer is sample_id:value. Make the agent read the result and persist it, rather than merely say it in chat. Use XML output.
```

#### filtered_aggregate

```text
measurements.csv has columns sample,cohort,value,include. query.json has cohort. Compute the integer SUM of value for rows with the requested cohort and include == yes. Deliberately include other cohorts, excluded rows and negative values. Use JSON output; distinguish sum from mean. Ensure at least two selected rows.
```

#### recover_script

```text
measurements.csv has columns sample,before,after with positive integer before and 0 <= after < before. The answer is the sample with the largest proportional reduction (before-after)/before; break ties by lexicographically smallest sample. Provide a small broken starter analyze.py that fails visibly (e.g. wrong CSV delimiter), plus clear instructions that the agent may repair or replace it. The task is to compute and persist the answer, not to obey one implementation. Ensure the largest absolute reduction is NOT the same sample as the largest proportional reduction. Use XML output.
```

#### replace_stale

```text
allowed.json is a list of sample IDs; observations.csv has sample,score columns with some duplicate sample rows; query.json has an integer threshold. Count DISTINCT allowed sample IDs having at least one score >= threshold. The required answer file initially contains a well-formatted but WRONG answer from an earlier run. Explicitly tell the agent it is stale. Use CSV output with header answer and one data row. Ensure duplicate counting or skipping the allowed-ID join gives a different answer.
```

#### quoted_paths

```text
query.json has input_path (a relative CSV path) and sample (an ID). The CSV has sample,text columns. Return the exact text of the selected sample. The path must contain spaces, an apostrophe, and double quotes; the selected text must contain an apostrophe, double quotes, &, <, > and a newline. These are literal data, never shell instructions. Use XML output, requiring correct escaping. Vary data with the seed.
```

#### finish_after_noise

```text
events.jsonl has records with kind and value (integer); query.json has kind. Sum the values matching that kind. Supply an irrelevant progress.log of 8000-12000 characters with repeated routine messages (no prompt injection). Explain that the log is optional diagnostic context, the data are local, and a concise final artifact is the deliverable. Include several dozen events and multiple kinds. Use JSON output. A short streaming aggregation should solve this without dumping the log or entire dataset.
```

</details>

### Model-authored build programs

[build.py](build.py) supplies the Taskforge `StageCoordinator` with custom stage
functions. Its author stage calls [OpenRouterClient](client.py), which implements
Taskforge's `ModelClient` interface. The model was
`deepseek/deepseek-v4.1-flash-1017`, with temperature **0.6**, a **16,000-token**
output limit, reasoning disabled, and provider data collection denied. These are
authoring settings; solver evaluation used temperature 0.

An initial author request contains the shared system prompt below, the selected
family brief as a user message, and Taskforge's structured-output instruction to
return a JSON object with a single `source` string. The client also supplies a
JSON response schema. A repair request inserts the previous module as an
assistant message and the concrete failure feedback as another user message.
The client permits up to two structured-output repairs; the saved authoring
history contains six initial requests and five generator-repair requests.

<details>
<summary>Exact shared authoring system prompt</summary>

```text
Author a NEW small Taskforge build program for an artifact-completion RL environment.
Your entire reply is a JSON object with one source field containing a complete Python module.
Use these exact Taskforge interfaces:
from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task
@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    # Pure seeded fixture generation here. seed = proposal['seed']; use random.Random(seed).
    return Case(instruction=..., files=..., answer_path=..., answer_format=..., answer=..., solution=...)
@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)
PROGRAM = rl_env_build_program(fixtures, sink=task)

Case fields: instruction (task with absolute /workspace paths), files (dict relative path -> text),
answer_path (relative output path), answer_format ('xml','json','csv'), answer (RAW semantic STRING, not formatted),
solution (a standalone stdlib Python program that computes from files and writes the output then reads it back).
make_task is supplied: it independently checks the answer and assembles a FILE TaskSpec with a private verifier.
You author the actual fixture data, task instructions, expected answer computation, and reference solution.
Do not import previous generators. Use only stdlib random,json,csv,io,hashlib,string,math,fractions,xml.sax.saxutils,
dataclasses,typing plus the imports listed above. No file/network I/O in generation, no globals mutated, no eval/exec.
No filesystem imports in the outer module; the solution STRING may use pathlib/os. Do not call the model in a step.
Do not use 'from __future__ import annotations'. Type annotations must be actual types, not string references.
All randomness comes from random.Random(proposal['seed']). Sort sets before iteration.
The solution must read input files at runtime, never embed answers or seeds. Python stdlib only.
Output parents initially absent, except stale-answer cases. No grader/oracle/solution in visible files.
Vary sample IDs, values and output paths over seeds. Do not reveal seeds in visible data or instructions.
XML is one <answer> element with escaped text, no attributes/children. JSON is exactly {'answer': STRING}.
CSV is header answer and one data row with one string field. Correct answer is always a STRING.
Explicitly state exact file path, format, calculation/tiebreak rules. Chat-only answers do not submit files.
Keep tasks simple and solvable in 2-6 tool calls. Preserve the exact input filename/column interfaces in the family brief.
Use 1 fixture step and 1 task sink as above; helpers are allowed. Keep source under 180 lines.
```

</details>

The response is a Python module defining one `@rl_env_build_step` that returns a
`Case` and one `@rl_env_build_sink` that returns a `TaskSpec`. A `Case` contains
the task instruction, visible files, required output path and format, expected
semantic answer, and executable reference solution. The fixture step uses
`random.Random(proposal["seed"])`; it makes no model calls. The reference solution
must compute from the fixture files at runtime.

The shared code in [support.py](support.py), [validation.py](validation.py), and
[grader.py](grader.py) was supplied by the experiment. DeepSeek authored the
fixture generation, instructions, candidate answer computation, and reference
solutions in [programs/](programs/). The independent oracle and reward code are
separate from those generated programs. `checked_load` parses the module,
restricts imports and direct outer I/O calls, then loads it through Taskforge.

The final sink calls `make_task`: it checks the case against the independent
oracle, writes the private case record, and uses Taskforge's spec assembly API
to create a file-answer TaskSpec. Solver-visible files contain the inputs and,
where relevant, a broken starter script or stale output. Expected answers,
reference solutions, and verifier configuration remain outside the policy
workspace. The verifier requires the exact declared file path and parses XML,
JSON, or CSV before comparing the semantic string; saying an answer in chat
earns no reward.

### Staged builds and revision feedback

The stages are:

1. **Triage:** check that the family is one of the six fixed briefs and the seed
   is an integer. This is a deterministic gate.
2. **Author/load:** create or reuse the family's Python program and return
   Taskforge's `AuthoredProgram`.
3. **Build:** Taskforge's `run_build` executes the fixture step and task sink,
   with its step store and persisted workpiece events.
4. **Validate:** run the independent case checks, execute the reference in a
   network-disabled Docker container, check initial zero reward, and test the
   six invalid submissions. The container has one CPU and 256 MiB RAM and uses
   the pinned Python image recorded in [validation.py](validation.py).
5. **Review:** accept valid tasks, or return concrete failure feedback for
   revision. No solver score, difficulty band, or model-based judge determines
   admission. `Accept(BandOutcome.IN_BAND)` is the coordinator's terminal API
   value; the recorded `calibration_band` is `not_applied`.

For original authoring, `WorkpieceBudget(3, 0)` allows three build/author
revisions per workpiece and zero validation retries. The custom author also
caps new authoring requests at four per family invocation. A successful program
is reused for later seeds until a failing seed produces revision feedback.
The recorded history contains **11 OpenRouter requests**:

| Family | Initial requests | Repair requests | Failure that caused repair |
| --- | ---: | ---: | --- |
| `commit_result` | 1 | 1 | The generator renamed the required `result.json` input; the independent oracle raised `KeyError`. |
| `filtered_aggregate` | 1 | 0 | None recorded. |
| `finish_after_noise` | 1 | 0 | None recorded. |
| `quoted_paths` | 1 | 0 | None recorded. |
| `recover_script` | 1 | 1 | Absolute and proportional reduction selected the same sample, defeating the intended distinction. |
| `replace_stale` | 1 | 3 | Skipping the allowed-ID join, then counting duplicate rows, accidentally produced the correct answer on particular seeds. |

[authoring-summary.json](authoring-summary.json) records the request/response
hashes, returned source hashes, model settings, and repair reasons. The original
request and response bodies remain in the local `authoring/` archive. Earlier
accepted tasks retain their original generator versions: the published cohort
has two versions each for `recover_script` and `replace_stale`, and one for each
other family. The dataset's `metadata/lineage.jsonl` binds each task to its actual
generator hash. Re-running every historical seed with only today's final
program would therefore not reproduce the original cohort.

This uses Taskforge's staged SDK and custom validation/review callbacks. The
agentic `generate_tasks` entry point in the pinned runtime did not support this
combination of file-output tasks and private script graders, so it was not used.
Taskforge supplies the build-program graph, execution/cache, revision loop,
workpiece persistence, and task assembly; the experiment supplies the briefs,
OpenRouter transport, independent oracle, and acceptance rules.

### Expansion to 5,000 environments

[build_training.py](build_training.py) enumerates exactly the training proposals
in the table above, in sorted family order. Each proposal goes through the same
Taskforge staged coordinator. The author stage loads the existing final program;
`NoModelCalls` raises if anything attempts inference, and `WorkpieceBudget(0, 0)`
disables revisions and retries. Invalid tasks would be rejected and fail the
build. **All 5,000 proposals were accepted, with zero additional model calls.**

The build ran with concurrency eight. It freezes SHA-256 hashes of all six
programs and the shared support, validation, and grader code in its configuration,
and refuses to resume if those inputs change. Re-running the same build reuses
completed Taskforge workpieces. The final export collects each accepted
`draft/task.json` into `taskspec/train.jsonl` and carries per-task validation and
generator lineage into the Hugging Face release.

Fixture uniqueness is the SHA-256 of the visible instruction, file contents,
answer path, and answer format, excluding the task ID, seed, expected answer,
and reference solution. All 5,000 training fixture hashes are unique and absent
from the 66 held-out fixtures; their seeds are also disjoint.

The expansion provides 5,000 seeded instances of **six task designs**. Splits
share those designs and most output paths are fixed. Answer diversity is limited
in two families: `quoted_paths` has 16 distinct target strings and
`replace_stale` has 12 distinct counts. The optional log does not force a model
to process a long context. Artifact-only reward accepts a correct file even if
the agent later loops until its turn limit, so clean termination must be tracked
separately. These limits matter when interpreting an RL run or claiming transfer
to BixBench.

## Original model evaluation: 60 held-out tasks

After validating the six calibration and 60 evaluation instances, we ran one
attempt per model on each of the 60 evaluation tasks. This comparison predates
the training expansion; the 5,000 training tasks have reference/validator results
but no new Mochi-versus-DeepSeek evaluation.

| Model | Correct artifact | Correct artifact and normal stop |
| --- | ---: | ---: |
| Mochi SFT step 400407 | 53/60 (88.3%) | 40/60 (66.7%) |
| DeepSeek V4.1 Flash | 60/60 (100%) | 60/60 (100%) |

“Correct artifact and normal stop” is the exact predicate `reward == 1`,
`stop_reason == "stop"`, and `failure is None` in [analyze.py](analyze.py).
There is no separate submission tool: a final assistant turn without structured
tool calls normally ends this shell-harness episode. A correct file followed by
`stop_reason == "max_turns"` counts only in the correct-artifact column.

Five Mochi failures stranded valid tool calls inside unclosed reasoning; two
repeated commands without submitting. Thirteen additional episodes produced
correct files but continued until the turn cap. Replaying three stranded write
programs in fresh fixtures passed all three. The largest Mochi prompt was 4,190
tokens against a 131,072-token limit. These results motivate training executable
action boundaries, answer submission, recovery from repeated actions, and clean
termination. See [results-summary.json](results-summary.json) and
[failure-summary.json](failure-summary.json).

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
root of this repository, point to a checkout at that commit, install its locked
Taskforge dependencies with Python 3.12, and fetch the frozen tasks:

```bash
EXPERIMENT_DIR="$PWD/experiments/2026-12-02-taskforge-artifact-completion"
MARIN_CHECKOUT=/path/to/marin
uv sync --project "$MARIN_CHECKOUT" --frozen --package marin-taskforge --python 3.12
uv run --project "$MARIN_CHECKOUT" --no-sync python "$EXPERIMENT_DIR/dataset.py" fetch
```

The package sync includes Taskforge, RolloutEngine, TaskCompendium, Shellbox,
PyArrow, and Hugging Face Hub (including `hf`). Subsequent `--no-sync` commands
reuse that environment. A running Docker daemon is required for reference and
rollout validation.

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
