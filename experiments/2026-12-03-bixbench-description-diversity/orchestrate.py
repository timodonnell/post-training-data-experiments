"""Generate and independently review model-written descriptions for frozen tasks."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import httpx
import pyarrow.parquet as pq
from baseline_runtime import BASELINE, ROOT, OpenRouterClient
from dotenv import dotenv_values
from prompts import AUTHOR, PLAN, REVIEW
from pydantic import BaseModel, ConfigDict, model_validator
from taskforge.llm.policy import LLMPolicy

AUTHOR_MODEL = "deepseek/deepseek-v4.1-flash-1017"
REVIEW_MODEL = "z-ai/glm-5.3"
DATA_REVISION = "8c031fe9f495fd251b2f25c83a8c04c0f6163542"
LOGGER = logging.getLogger(__name__)


class Structured(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Presentation(Structured):
    id: int
    label: str
    guidance: str


class Plan(Structured):
    presentations: list[Presentation]


class Rewrite(Structured):
    task_id: str
    instruction: str


class Rewrites(Structured):
    tasks: list[Rewrite]

    @model_validator(mode="after")
    def unique_task_ids(self):
        if len({task.task_id for task in self.tasks}) != len(self.tasks):
            raise ValueError(
                "Each task_id must appear exactly once; remove duplicate entries."
            )
        return self


class Review(Structured):
    task_id: str
    accepted: bool
    semantic_equivalence: bool
    substantial_rewording: bool
    issues: list[str]


class Reviews(Structured):
    tasks: list[Review]

    @model_validator(mode="after")
    def unique_task_ids(self):
        if len({task.task_id for task in self.tasks}) != len(self.tasks):
            raise ValueError(
                "Each task_id must appear exactly once; remove duplicate entries."
            )
        return self


@dataclass(frozen=True)
class SourceTask:
    task_id: str
    family: str
    instruction: str
    case: dict
    task: dict


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def source_tasks() -> list[SourceTask]:
    snapshot = BASELINE / ".hf-verify-training"
    release = read(snapshot / "release.json")
    path = snapshot / "data/train.parquet"
    assert digest(path.read_bytes()) == release["files_sha256"]["data/train.parquet"]
    rows = pq.read_table(
        path, columns=["task_id", "family", "case_json", "task_json"]
    ).to_pylist()
    grouped = defaultdict(list)
    for row in rows:
        case = json.loads(row["case_json"])
        task = json.loads(row["task_json"])
        assert task["context"]["events"] == [
            {"type": "message", "role": "user", "content": case["instruction"]}
        ]
        grouped[row["family"]].append(
            SourceTask(row["task_id"], row["family"], case["instruction"], case, task)
        )
    rng = random.Random(20261203)
    for group in grouped.values():
        rng.shuffle(group)
    tasks = []
    for index in range(max(map(len, grouped.values()))):
        for family in sorted(grouped):
            if index < len(grouped[family]):
                tasks.append(grouped[family][index])
    assert len(tasks) == 5000
    return tasks


def credential(path: Path | None) -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and path is not None:
        key = dotenv_values(path).get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Provide OPENROUTER_API_KEY or --credential-file.")
    return key


async def completion(
    key: str,
    model: str,
    directory: Path,
    system: str,
    payload: object,
    schema: type[BaseModel],
    temperature: float,
    max_tokens: int,
):
    reasoning = (
        {"enabled": True, "effort": "low"}
        if model == REVIEW_MODEL
        else {"enabled": False}
    )
    client = OpenRouterClient(key, directory, model=model, reasoning=reasoning)
    client.count = max(
        (int(p.name.split("-")[1]) for p in directory.glob("call-*")), default=0
    )
    policy = LLMPolicy(
        max_tokens=max_tokens, temperature=temperature, max_continuations=0
    )
    try:
        for attempt in range(5):
            try:
                result = await client.complete_structured(
                    [
                        {"role": "system", "content": system},
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                    schema,
                    policy,
                )
                return result.value, str(directory.relative_to(ROOT)), client.count
            except (httpx.TimeoutException, httpx.TransportError) as error:
                if attempt == 4:
                    raise
                LOGGER.warning(
                    "Transport retry for %s: %s", directory.name, type(error).__name__
                )
            except httpx.HTTPStatusError as error:
                if (
                    error.response.status_code not in (408, 429, 500, 502, 503, 504)
                    or attempt == 4
                ):
                    raise
                LOGGER.warning(
                    "HTTP %s retry for %s", error.response.status_code, directory.name
                )
            await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    finally:
        await client.http.aclose()
    raise AssertionError("Retry loop exited without a result")


async def make_plan(key: str, run: Path) -> Plan:
    destination = run / "plan.json"
    if destination.exists():
        return Plan.model_validate(read(destination))
    plan, _, _ = await completion(
        key,
        AUTHOR_MODEL,
        run / "planner",
        PLAN,
        {"number_of_tasks": 5000, "number_of_presentations": 120},
        Plan,
        1.0,
        18000,
    )
    assert {p.id for p in plan.presentations} == set(range(120))
    assert len(plan.presentations) == 120
    save(destination, plan.model_dump())
    return plan


def mechanical_issues(source: SourceTask, instruction: str) -> list[str]:
    issues = []
    if "/workspace/" + source.case["answer_path"] not in instruction:
        issues.append("The exact absolute output path is missing.")
    if instruction.strip() == source.instruction.strip():
        issues.append("The proposed instruction is unchanged.")
    if source.task_id in instruction or str(source.case["seed"]) in instruction:
        issues.append("The rewrite exposes the task ID or seed.")
    if len(instruction.split()) > 400:
        issues.append("The instruction exceeds the 400-word maximum.")
    return issues


async def generate_batch(
    key: str,
    run: Path,
    batch_index: int,
    batch: list[SourceTask],
    presentations: dict[int, Presentation],
    config_hash: str,
) -> None:
    pending = []
    current_config = read(run / "configs" / f"{config_hash}.json")
    for source in batch:
        path = run / "records" / f"{source.task_id}.json"
        if not path.exists():
            pending.append(source)
            continue
        previous_config = read(run / "configs" / f"{read(path)['config_sha256']}.json")
        # Batch size changes transport grouping, not an accepted task's contract.
        if any(
            previous_config[key] != value
            for key, value in current_config.items()
            if key != "batch_size"
        ):
            raise ValueError("Generation contract changed; use a new run directory.")
    if not pending:
        return
    feedback = {}
    for previous in (run / "failures").glob("*.json"):
        feedback.update(read(previous))
    for revision in range(4):
        if not pending:
            return
        payload = []
        for source in pending:
            style_id = int(digest(source.task_id.encode())[:12], 16) % 120
            item = {
                "task_id": source.task_id,
                "original_instruction": source.instruction,
                "presentation_brief": presentations[style_id].model_dump(),
                "variation_key": digest(source.task_id.encode())[:16],
            }
            if source.task_id in feedback:
                item["previous_attempt"] = feedback[source.task_id]
                item["repair_priority"] = (
                    "Resolve the review findings first. Presentation guidance applies only to your "
                    "wording and must never add solver deliverables. Ignore any conflicting style guidance."
                )
            payload.append(item)
        directory = run / "author" / f"batch-{batch_index:04d}" / f"revision-{revision}"
        authored, author_dir, author_call = await completion(
            key,
            AUTHOR_MODEL,
            directory,
            AUTHOR,
            payload,
            Rewrites,
            1.0,
            7000,
        )
        rewrites = {item.task_id: item.instruction for item in authored.tasks}
        expected = {source.task_id for source in pending}
        if set(rewrites) != expected or len(authored.tasks) != len(expected):
            for source in pending:
                feedback[source.task_id] = {
                    "instruction": rewrites.get(source.task_id, ""),
                    "issues": [
                        "Return each requested task_id exactly once. Do not omit, duplicate or add tasks."
                    ],
                }
            LOGGER.warning(
                "Retrying batch %s after an author task-ID mismatch", batch_index
            )
            continue
        save(directory / "parsed.json", authored.model_dump())
        review_payload = [
            {
                "task_id": source.task_id,
                "original_instruction": source.instruction,
                "rewritten_instruction": rewrites[source.task_id],
            }
            for source in pending
        ]
        directory = run / "review" / f"batch-{batch_index:04d}" / f"revision-{revision}"
        reviewed, review_dir, review_call = await completion(
            key,
            REVIEW_MODEL,
            directory,
            REVIEW,
            review_payload,
            Reviews,
            0.0,
            16000,
        )
        reviews = {item.task_id: item for item in reviewed.tasks}
        if set(reviews) != expected or len(reviewed.tasks) != len(expected):
            raise ValueError(
                f"Reviewer returned the wrong task IDs for batch {batch_index}"
            )
        save(directory / "parsed.json", reviewed.model_dump())
        rejected = []
        for source in pending:
            review = reviews[source.task_id]
            instruction = rewrites[source.task_id]
            issues = mechanical_issues(source, instruction) + review.issues
            if not (
                review.accepted
                and review.semantic_equivalence
                and review.substantial_rewording
            ):
                issues.append(
                    "The independent reviewer did not accept both semantic equivalence and substantial rewording."
                )
            if issues:
                rejected.append(source)
                feedback[source.task_id] = {
                    "instruction": instruction,
                    "issues": issues,
                }
                continue
            save(
                run / "records" / f"{source.task_id}.json",
                {
                    "task_id": source.task_id,
                    "family": source.family,
                    "instruction": instruction,
                    "original_instruction_sha256": digest(source.instruction.encode()),
                    "instruction_sha256": digest(instruction.encode()),
                    "config_sha256": config_hash,
                    "author_model": AUTHOR_MODEL,
                    "review_model": REVIEW_MODEL,
                    "author_directory": author_dir,
                    "author_call": author_call,
                    "review_directory": review_dir,
                    "review_call": review_call,
                    "review": review.model_dump(),
                    "revision": revision,
                    "presentation_id": int(digest(source.task_id.encode())[:12], 16)
                    % 120,
                },
            )
        pending = rejected
        LOGGER.info(
            "Batch %s revision %s: accepted %s, need repair %s",
            batch_index,
            revision,
            len(expected) - len(pending),
            len(pending),
        )
    if pending:
        save(run / "failures" / f"batch-{batch_index:04d}.json", feedback)
        raise ValueError(
            f"Batch {batch_index} has {len(pending)} unrepaired descriptions"
        )


async def run(args: argparse.Namespace) -> None:
    key = credential(args.credential_file)
    run_dir = ROOT / "run"
    plan = await make_plan(key, run_dir)
    if args.mode == "plan":
        return
    config = {
        "source_revision": DATA_REVISION,
        "author_model": AUTHOR_MODEL,
        "review_model": REVIEW_MODEL,
        "author_prompt_sha256": digest(AUTHOR.encode()),
        "review_prompt_sha256": digest(REVIEW.encode()),
        "plan_sha256": digest((run_dir / "plan.json").read_bytes()),
        "batch_size": args.batch_size,
    }
    config_hash = digest(json.dumps(config, sort_keys=True).encode())
    save(run_dir / "configs" / f"{config_hash}.json", config)
    tasks = source_tasks()[: args.limit]
    presentations = {p.id: p for p in plan.presentations}
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(index: int, batch: list[SourceTask]) -> None:
        async with semaphore:
            await generate_batch(key, run_dir, index, batch, presentations, config_hash)

    results = await asyncio.gather(
        *[
            one(index // args.batch_size, tasks[index : index + args.batch_size])
            for index in range(0, len(tasks), args.batch_size)
        ],
        return_exceptions=True,
    )
    failures = [str(result) for result in results if isinstance(result, BaseException)]
    save(
        run_dir / "latest-generation.json",
        {
            "config_sha256": config_hash,
            "requested": len(tasks),
            "batch_failures": failures,
            "accepted": sum(
                (run_dir / "records" / f"{task.task_id}.json").exists()
                for task in tasks
            ),
        },
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} failed batches; see run/latest-generation.json"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "generate"])
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--credential-file", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    asyncio.run(run(args))
