---
license: apache-2.0
language:
- en
task_categories:
- text-generation
size_categories:
- n<1K
tags:
- synthetic
- reinforcement-learning
- tool-use
- taskforge
- artifact-completion
configs:
- config_name: default
  data_files:
  - split: calibration
    path: data/calibration.parquet
  - split: evaluation
    path: data/evaluation.parquet
---

# Taskforge artifact completion

66 small, executable synthetic environments for diagnosing whether a coding
agent computes an answer, saves it to the required file, and terminates.
DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`) authored six Taskforge
build programs from fixed capability briefs. Taskforge's staged SDK built and
validated the instances. Companion code and experiment results are maintained
in [post-training-data-experiments](https://github.com/timodonnell/post-training-data-experiments).

## Splits and intended use

| Split | Tasks | Seeds | Purpose |
| --- | ---: | --- | --- |
| calibration | 6 | 4100 | One integration/control case per family |
| evaluation | 60 | 5100–5109 | Frozen paired model evaluation |

There is no training split. Generate new instances for RL rather than training
on this evaluated cohort. Seeds are disjoint, but the two splits share six
generator families; they do not measure transfer to unseen templates.

The families are `commit_result`, `filtered_aggregate`, `recover_script`,
`replace_stale`, `quoted_paths`, and `finish_after_noise`. They exercise answer
submission, aggregation, broken-starter recovery, stale-answer replacement,
path/XML escaping, and aggregation with optional diagnostic context. The optional
log does not force long-context reasoning. Five families use fixed output paths.

## Loading and executing

```python
from datasets import load_dataset
from taskcompendium.models import TaskSpec

# Set revision to the immutable commit recorded in the companion dataset.json.
rows = load_dataset("timodonnell/taskforge-artifact-completion",
                    revision=revision, split="evaluation")
task = TaskSpec.model_validate_json(rows[0]["task_json"])
```

The canonical `taskspec/*.jsonl` files retain the exact TaskSpecs from the original
experiment, without changing task IDs or source provenance. The Parquet files
contain readable metadata plus lossless `task_json`, `case_json`,
`generator_sha256`, and `validation_json` columns. `intended_use` is `evaluation`
for this diagnostic release, including the calibration controls.

Each TaskSpec includes all visible fixtures, the required output path, the
private script verifier and expected answer, and a public Docker image pinned
by digest. The runtime dependencies are the Marin workspace at commit
`4aab2cff9e0a7d105928ba0bdc575ee5c43c6610` (TaskCompendium schema `0.30`),
RolloutEngine, Shellbox, and Docker. Taskforge is needed for regeneration.
No remote fixture store or model API key is needed to execute reference controls.

The policy should receive only the task context and worker resources. Keep
verifier resources, expected answers, reference programs, and `case_json` out of
the policy workspace. Reward is binary and depends on the correctly parsed file
at the designated path. A correct file can earn reward even if the model later
hits the turn cap; clean termination is a separate episode metric.

## Validation and provenance

All 66 reference solutions passed in Docker. All 396 negative checks rejected
missing, empty, malformed, duplicated, wrong-location/chat-only, or incorrect
submissions. Fixtures regenerated identically without the build cache under a
different Python hash seed. The release preserves per-task validation records,
exact generator versions, lineage, and SHA-256 checksums in `release.json` and
`metadata/`.

Validation uses independent deterministic answer oracles and executable
reference solutions. It is not a blind LLM review, an adversarial review, or an
RL Data Atlas admission decision. No task was selected or discarded based on
the evaluated models' scores. Final generator files can differ from earlier
accepted versions; use the per-task generator hash for exact regeneration.

The data are synthetic. This release contains task fixtures and verification
material, not model weights, API credentials, or model evaluation traces.
