"""Exercise rewritten training instructions with the existing shell-agent harness."""

import argparse
import asyncio
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from baseline_runtime import baseline_rollout
from orchestrate import AUTHOR_MODEL, ROOT, credential, save
from taskcompendium.models import TaskSpec


async def evaluate(args: argparse.Namespace) -> None:
    key = credential(args.credential_file)
    source = args.release / "taskspec/train.jsonl"
    population = [
        TaskSpec.model_validate_json(line) for line in source.read_text().splitlines()
    ]
    if not 0 < args.limit <= len(population):
        raise ValueError("Sample size must be within the training population.")
    tasks = (
        random.Random(args.seed).sample(population, args.limit)
        if args.seed is not None
        else population[: args.limit]
    )
    selection = {
        "method": "Uniform random sample without replacement"
        if args.seed is not None
        else "First tasks in fixed, family-interleaved shuffled training order",
        "seed": args.seed,
        "population": len(population),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "model": AUTHOR_MODEL,
        "task_ids": [task.id for task in tasks],
    }
    manifest = args.output_root / f"run/selection-{args.limit}.json"
    if manifest.exists() and json.loads(manifest.read_text()) != selection:
        raise ValueError(
            "Output directory contains a different sample; choose a fresh --output-root."
        )
    save(manifest, selection)
    semaphore = asyncio.Semaphore(args.concurrency)
    connection = (
        "https://openrouter.ai/api/v1",
        {"Authorization": "Bearer " + key},
        AUTHOR_MODEL,
    )
    results = await asyncio.gather(
        *[
            baseline_rollout(
                task, "deepseek", connection, semaphore, output_root=args.output_root
            )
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
        "selection": selection,
        "family_counts": dict(Counter(row["family"] for row in results)),
        "scope": "Sampled solvability of rewritten training tasks; not held-out benchmark performance.",
        "failures": [
            {key: row.get(key) for key in ["id", "reward", "failure", "stop_reason"]}
            for row in results
            if row.get("reward") != 1
            or row.get("failure")
            or row.get("stop_reason") != "stop"
        ],
    }
    save(args.output_root / f"run/solver-results-{args.limit}.json", results)
    save(args.output_root / f"run/solver-validation-{args.limit}.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument(
        "--seed",
        type=int,
        help="Uniformly sample training tasks with this random seed.",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--credential-file", type=Path)
    asyncio.run(evaluate(parser.parse_args()))
