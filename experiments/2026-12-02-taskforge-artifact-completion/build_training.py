"""Expand the six frozen Taskforge programs into validated training instances."""

import argparse
import asyncio
import hashlib
import json
import logging
from collections import Counter

from taskforge.llm.policy import LLMPolicy
from taskforge.stage30_author.author import AuthoredProgram
from taskforge.stage40_build_with_program.run import run_build
from taskforge.stage40_build_with_program.step_store import model_digest
from taskforge.stage60_review.decision import Accept, BandOutcome, Reject
from taskforge.stage_coordinator.coordinator import (
    StageCoordinator,
    WorkpieceBudget,
    run_workpiece,
)
from taskforge.stage_coordinator.event_log import InMemoryEventLog, JsonEventStore
from taskforge.stage_coordinator.stage_functions import StageFunctions
from taskforge.stage_coordinator.workpiece_machine import Terminal

from briefs import FAMILIES
from build import checked_load, triage, validate
from dataset import read_json, sha256, write_json
from support import ROOT

TRAIN_COUNT = 5000
FIRST_SEED = 100000
POLICY = LLMPolicy()
LOGGER = logging.getLogger(__name__)


class NoModelCalls:
    """The existing model-authored programs generate fixtures without inference."""

    model = "frozen-generators-no-model-calls"

    async def complete(self, *args, **kwargs):
        raise RuntimeError("This expansion must not make model calls")

    async def complete_structured(self, *args, **kwargs):
        raise RuntimeError("This expansion must not make model calls")


def fixture_digest(case: dict) -> str:
    """Hash solver inputs without task IDs, seeds, expected answers or solutions."""
    visible = {
        key: case[key]
        for key in ("instruction", "files", "answer_path", "answer_format")
    }
    return hashlib.sha256(json.dumps(visible, sort_keys=True).encode()).hexdigest()


def proposals() -> list[dict]:
    families = sorted(FAMILIES)
    return [
        {"family": family, "seed": seed, "split": "train"}
        for index, family in enumerate(families)
        for seed in range(
            FIRST_SEED,
            FIRST_SEED
            + TRAIN_COUNT // len(families)
            + (index < TRAIN_COUNT % len(families)),
        )
    ]


async def build_training(concurrency: int) -> None:
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    sources = {
        family: (ROOT / "programs" / f"{family}.py").read_text() for family in FAMILIES
    }
    source_hashes = {
        family: hashlib.sha256(source.encode()).hexdigest()
        for family, source in sources.items()
    }
    config = {
        "count": TRAIN_COUNT,
        "first_seed": FIRST_SEED,
        "generator_sha256": source_hashes,
        "support_sha256": {
            name: sha256(ROOT / name)
            for name in ("support.py", "validation.py", "grader.py")
        },
    }
    config_path = ROOT / "taskforge" / "training-config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(
            "Training inputs changed; use a fresh experiment copy to avoid stale build evidence"
        )
    write_json(config_path, config)

    async def author(proposal, revision):
        assert revision is None
        source = sources[proposal["family"]]
        return AuthoredProgram(checked_load(source), source)

    async def review(summary):
        return (
            Accept(BandOutcome.IN_BAND)
            if summary["valid"]
            else Reject(summary["failure"])
        )

    model = NoModelCalls()
    coordinator = StageCoordinator(
        StageFunctions(triage, author, checked_load, run_build, validate, review),
        WorkpieceBudget(0, 0),
        ROOT / "taskforge",
        JsonEventStore(ROOT / "taskforge"),
        model,
        POLICY,
        model_digest(model, POLICY),
    )
    semaphore = asyncio.Semaphore(concurrency)
    completed = 0

    async def one(proposal):
        nonlocal completed
        task_id = f"{proposal['family']}-{proposal['seed']}"
        async with semaphore:
            terminal = await run_workpiece(
                coordinator, task_id, proposal, InMemoryEventLog()
            )
            if terminal != Terminal.ACCEPTED:
                raise RuntimeError(
                    f"{task_id} was {terminal}; inspect its Taskforge workpiece"
                )
            completed += 1
            if completed % 100 == 0 or completed == TRAIN_COUNT:
                LOGGER.info(
                    "Validated %s / %s training environments", completed, TRAIN_COUNT
                )
        return task_id

    async with asyncio.TaskGroup() as group:
        jobs = [group.create_task(one(proposal)) for proposal in proposals()]
    task_ids = [job.result() for job in jobs]

    seen = {}
    heldout_hashes = {}
    heldout_seeds = set()
    for split in ("calibration", "evaluation"):
        for line in (ROOT / "taskspec" / f"{split}.jsonl").read_text().splitlines():
            task_id = json.loads(line)["id"]
            case = read_json(ROOT / "cases" / f"{task_id}.json")
            heldout_hashes[fixture_digest(case)] = task_id
            heldout_seeds.add(case["seed"])
    family_counts = Counter()
    answers = {family: Counter() for family in FAMILIES}
    lines = []
    negative_checks = 0
    for task_id in task_ids:
        case = read_json(ROOT / "cases" / f"{task_id}.json")
        digest = fixture_digest(case)
        assert digest not in heldout_hashes, (task_id, heldout_hashes.get(digest))
        assert digest not in seen, (task_id, seen.get(digest))
        assert case["seed"] not in heldout_seeds
        seen[digest] = task_id
        family_counts[case["family"]] += 1
        answers[case["family"]][case["answer"]] += 1
        round_dir = ROOT / "taskforge/workpieces" / task_id / "rounds/0"
        validation = read_json(round_dir / "validation.json")
        assert validation["valid"]
        negative_checks += len(validation["reference"]["negative_controls"])
        lines.append(json.dumps(read_json(round_dir / "draft/task.json")))
    assert len(lines) == TRAIN_COUNT
    (ROOT / "taskspec/train.jsonl").write_text("\n".join(lines) + "\n")
    summary = {
        **config,
        "release": "2026-12-03-v2",
        "family_counts": dict(sorted(family_counts.items())),
        "reference_passes": len(lines),
        "negative_control_rejections": negative_checks,
        "unique_visible_fixtures": len(seen),
        "heldout_fixture_overlap": 0,
        "heldout_seed_overlap": 0,
        "heldout_instances": len(heldout_hashes),
        "model_calls": 0,
        "answer_diversity": {
            family: {
                "distinct_answers": len(counts),
                "largest_answer_frequency": max(counts.values()),
            }
            for family, counts in sorted(answers.items())
        },
        "selection": "All 5,000 proposed instances accepted; no solver-performance filtering.",
        "scope": "New seeded instances of six existing templates, not 5,000 independent task designs.",
    }
    write_json(ROOT / "training-summary.json", summary)
    LOGGER.info("Completed training build: %s", json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    asyncio.run(build_training(args.concurrency))
