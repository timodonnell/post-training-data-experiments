---
license: apache-2.0
pretty_name: RL data for BixBench artifact-completion failures
language:
- en
task_categories:
- text-generation
size_categories:
- 1K<n<10K
tags:
- synthetic
- reinforcement-learning
- tool-use
- taskforge
- artifact-completion
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: calibration
    path: data/calibration.parquet
  - split: evaluation
    path: data/evaluation.parquet
---

# RL data for BixBench artifact-completion failures

Synthetic Taskforge environments targeting missing answer-file submissions and
related tool-use and stopping problems observed in Mochi's BixBench traces.
They contain no BixBench benchmark examples. Improvement on BixBench after RL
has not been measured. The published repository keeps its `timodonnell/taskforge-artifact-completion`
ID, and task IDs remain unchanged.

5,000 executable training environments plus 66 frozen diagnostic environments
for teaching a coding agent to compute an answer and save it to the required file.
Clean termination is measured separately from the artifact-only reward.
DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`) authored six Taskforge
build programs from fixed capability briefs. Taskforge's staged SDK built and
validated the instances. Companion code and experiment results are maintained
in [post-training-data-experiments](https://github.com/timodonnell/post-training-data-experiments).

## Splits and intended use

| Split | Tasks | Seeds | Purpose |
| --- | ---: | --- | --- |
| train | 5,000 | 100000–100833 (first two families); 100000–100832 (others) | RL training |
| calibration | 6 | 4100 | One integration/control case per family |
| evaluation | 60 | 5100–5109 | Frozen paired model evaluation |

Train only on `train`; keep the original calibration and evaluation instances
held out. All 5,066 visible fixtures are unique and training seeds do not overlap
the diagnostic seeds. Splits share the same six generator families, so evaluation
measures new instances of familiar templates, not transfer to unseen templates.
The v1 evaluated cohort is byte-for-byte unchanged. This expansion uses the
existing DeepSeek-authored generators and makes no additional model calls.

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
                    revision=revision, split="train")
task = TaskSpec.model_validate_json(rows[0]["task_json"])
```

The canonical `taskspec/*.jsonl` files contain executable TaskSpecs. The original
calibration and evaluation TaskSpecs retain their exact bytes, IDs and provenance.
Training tasks have new IDs and a `train` tag; their source revision identifies the
same generator contract, while the release and lineage identify the new cohort. The Parquet files
contain readable metadata plus lossless `task_json`, `case_json`,
`generator_sha256`, and `validation_json` columns. `intended_use` is `training`
for train rows and `evaluation` for both diagnostic splits. Private training cases
are bundled in `cases/train.jsonl` as well as the Parquet `case_json` column.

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

All 5,066 reference solutions passed in Docker. All 30,396 negative checks rejected
missing, empty, malformed, duplicated, wrong-location/chat-only, or incorrect
submissions. Fixtures regenerated identically without the build cache under a
different Python hash seed. In addition, 48 full rollout/private-verifier controls
on the first and last training seed of each family passed (12 correct references
and 36 rejected chat-only, wrong-path, or literal-tool-markup submissions). The release preserves per-task validation records,
exact generator versions, lineage, and SHA-256 checksums in `release.json` and
`metadata/`.

Validation uses independent deterministic answer oracles and executable
reference solutions. It is not a blind LLM review, an adversarial review, or an
RL Data Atlas admission decision. No task was selected or discarded based on
the evaluated models' scores. Final generator files can differ from earlier
accepted versions; use the per-task generator hash for exact regeneration.

This is an instance-scale expansion, not new task-family diversity. The quoted-text
family has only 16 distinct target strings, and distinct-count answers span 12
values. Exact-fixture uniqueness does not remove these small answer spaces.
For the first RL run, retain a clean-stop metric: artifact reward alone still
does not penalize looping after a successful write. Model performance on the
5,000 new instances and transfer after RL have not been measured.

The data are synthetic. This release contains task fixtures and verification
material, not model weights, API credentials, or model evaluation traces.
