---
license: apache-2.0
pretty_name: BixBench artifact completion with diverse model-written descriptions
language:
- en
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

# BixBench artifact completion with diverse model-written descriptions

5,000 executable RL training tasks with individually rewritten descriptions.
DeepSeek V4.1 Flash wrote the descriptions and 120 presentation briefs. GLM 5.3
independently accepted every released rewrite for semantic equivalence and
substantial rewording. The orchestrator authored generation, validation and
packaging code; it did not author or edit task descriptions. Packaging verifies
that each description exactly matches its saved DeepSeek response.

The source is `timodonnell/taskforge-artifact-completion` at revision
`8c031fe9f495fd251b2f25c83a8c04c0f6163542`. All files, calculations, reference
programs, expected answers, output paths, tools and graders are preserved.
The 6 calibration and 60 evaluation tasks retain their original bytes. Keep both
held-out splits out of RL training. This is a replacement for the original
5,000-task training split; the two versions share the same underlying fixtures.

After normalizing file paths and numbers, the original set has 6 distinct
descriptions and this variant has 5,000. Distinct first-12-word openings increase
from 6 to 4,711. Median nearest-neighbor word 2–4-gram TF-IDF cosine similarity
falls from 1.000 to 0.239. This measures wording diversity within the same six
computational templates. It does not establish broader skill coverage.

All 5,000 tasks passed independent answer checks and executable-contract identity
checks. A fixed balanced sample of 60 rewritten training tasks was solved by
DeepSeek in the real shell-agent harness: 60/60 correct saved artifacts and 60/60
clean stops. The solver used fresh contexts without authoring history, but was
the same model that wrote the descriptions; other solvers may perform differently.
Neither model was evaluated on all 5,000 rewrites. No RL training
or BixBench transfer evaluation has run. Baseline Docker reference evidence is
reused for the unchanged executable components; model-based semantic review can
still miss ambiguities.

Use `taskspec/train.jsonl` or the Parquet `task_json` column with TaskCompendium
schema 0.30 and the pinned Marin runtime in the experiment README. Keep private
verifier resources, expected answers, `case_json` and reference programs outside
the policy workspace. Binary reward checks the saved artifact; it does not
penalize continued looping after a successful write.

The release includes original generator programs, all model prompts and responses,
rejected attempts and repairs, per-task authorship and review evidence, and
SHA-256 checksums. See `metadata/`, `generation/` and `release.json`. Companion
code and exact reproduction commands are in the
[experiment README](https://github.com/timodonnell/post-training-data-experiments/tree/main/experiments/2026-12-03-bixbench-description-diversity).
