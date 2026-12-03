"""Exercise rewritten training instructions with the existing shell-agent harness."""

import argparse
import asyncio
import json
from pathlib import Path

from baseline_runtime import baseline_rollout
from orchestrate import AUTHOR_MODEL, ROOT, credential, save
from taskcompendium.models import TaskSpec


async def evaluate(args: argparse.Namespace) -> None:
    key = credential(args.credential_file)
    tasks = [
        TaskSpec.model_validate_json(line)
        for line in (args.release / "taskspec/train.jsonl").read_text().splitlines()
    ][: args.limit]
    semaphore = asyncio.Semaphore(args.concurrency)
    connection = (
        "https://openrouter.ai/api/v1",
        {"Authorization": "Bearer " + key},
        AUTHOR_MODEL,
    )
    results = await asyncio.gather(
        *[
            baseline_rollout(task, "deepseek", connection, semaphore, output_root=ROOT)
            for task in tasks
        ]
    )
    summary = {
        "model": AUTHOR_MODEL,
        "count": len(results),
        "correct_artifact": sum(result.get("reward") == 1 for result in results),
        "correct_artifact_and_clean_stop": sum(
            result.get("reward") == 1
            and result.get("stop_reason") == "stop"
            and result.get("failure") is None
            for result in results
        ),
        "selection": "First tasks in fixed, family-interleaved shuffled training order; no accuracy-based selection.",
        "scope": "Sampled solvability of rewritten training tasks; not held-out benchmark performance.",
        "failures": [
            {key: row.get(key) for key in ["id", "reward", "failure", "stop_reason"]}
            for row in results
            if row.get("reward") != 1 or row.get("failure")
        ],
    }
    save(ROOT / f"run/solver-validation-{args.limit}.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--credential-file", type=Path)
    asyncio.run(evaluate(parser.parse_args()))
