# Experiments

Use one directory per experiment, named `YYYY-MM-DD-short-description`.
Keep the structure small; introduce shared code only when multiple experiments
actually need it.

An experiment should contain:

- `README.md`: the question, method, result, limitations, and exact reproduction commands.
- Runnable scripts and any generator programs used by the experiment.
- An executed notebook or compact result tables, with source/model identities.
- `dataset.json`: external dataset location, immutable revision, split counts,
  checksums, and intended use, when there is a generated dataset.
- An experiment-specific `.gitignore` for downloaded data, raw traces, credentials,
  and caches. Preserve original evidence locally when reorganizing an experiment.

Use environment variables for API credentials; never put keys or authorization
headers in datasets, traces, notebooks, or Git. Keep evaluated instances separate
from future training instances and state when splits share generator templates.

Experiments may use a pinned Marin checkout for Taskforge, TaskCompendium,
RolloutEngine, and Shellbox. Document that dependency in the experiment rather
than copying those libraries here. An Atlas entry is a separate publication step;
hosting tasks on Hugging Face does not register or approve them for training.
