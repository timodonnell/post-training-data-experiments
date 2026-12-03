# Post-training data experiments

Small, reproducible experiments for generating and evaluating post-training data.
Each experiment lives in one directory under [`experiments/`](experiments/).
Code, experiment notes, notebooks, and compact results belong in Git. Generated
datasets live on Hugging Face at pinned revisions; large local traces and caches
are ignored.

| Experiment | Question | Result |
| --- | --- | --- |
| [RL data for BixBench artifact-completion failures](experiments/2026-12-02-taskforge-artifact-completion/) | Can small generated environments reproduce missing submissions and poor stopping behavior seen on BixBench? | 5,000/5,000 training references pass; 30,000 invalid-submission checks rejected; 48/48 harness controls pass. Original 60-task model evaluation: Mochi 53/60 correct artifacts, 40/60 clean completions; DeepSeek V4.1 Flash 60/60 on both. |
| [Diverse BixBench task descriptions](experiments/2026-12-03-bixbench-description-diversity/) | Can model-authored rewrites reduce repeated wording while preserving executable tasks? | 5,000 distinct normalized descriptions, independently reviewed by GLM 5.3; DeepSeek solves 60/60 sampled rewrites with clean stops. |

See [experiment conventions](experiments/README.md) when adding an experiment.
The existing Apache-2.0 license applies to this repository.
