"""Export, fetch, and verify the immutable synthetic task release."""

import argparse
import asyncio
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.models import TaskSpec
from taskforge.llm.policy import LLMPolicy
from taskforge.stage30_author.loader import load_program_source
from taskforge.stage40_build_with_program.context import RLEnvBuildContext

from support import Case, ROOT
from validation import IMAGE, check_instance

COUNTS = {"calibration": 6, "evaluation": 60, "train": 5000}
BASE_COMMIT = "4aab2cff9e0a7d105928ba0bdc575ee5c43c6610"
SCHEMA = pa.schema(
    [
        ("task_id", pa.string()),
        ("family", pa.string()),
        ("seed", pa.int64()),
        ("split", pa.string()),
        ("intended_use", pa.string()),
        ("instruction", pa.string()),
        ("answer_format", pa.string()),
        ("output_path", pa.string()),
        ("task_json", pa.string()),
        ("case_json", pa.string()),
        ("generator_sha256", pa.string()),
        ("validation_json", pa.string()),
    ]
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def export_release(destination: Path) -> None:
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Choose an empty release directory: {destination}")
    for name in ["data", "taskspec", "cases", "generators", "metadata"]:
        (destination / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "dataset_card.md", destination / "README.md")
    shutil.copyfile(ROOT.parents[1] / "LICENSE", destination / "LICENSE")
    lineage = []
    validations = []
    for split, count in COUNTS.items():
        source = ROOT / "taskspec" / f"{split}.jsonl"
        shutil.copyfile(source, destination / "taskspec" / source.name)
        lines = source.read_text().splitlines()
        assert len(lines) == count
        records = []
        training_cases = []
        for line in lines:
            task = TaskSpec.model_validate_json(line)
            case = read_json(ROOT / "cases" / f"{task.id}.json")
            check_instance(case["family"], {k: case[k] for k in Case.model_fields})
            rounds = ROOT / "taskforge/workpieces" / task.id / "rounds"
            drafts = sorted(
                rounds.glob("*/draft/task.json"), key=lambda p: int(p.parents[1].name)
            )
            draft = drafts[-1]
            assert TaskSpec.model_validate_json(draft.read_text()) == task
            validation = read_json(draft.parent.parent / "validation.json")
            assert (
                validation["valid"] and validation["reference"]["reference_reward"] == 1
            )
            assert all(
                v == 0 for v in validation["reference"]["negative_controls"].values()
            )
            programs = sorted(
                (draft.parent.parent / "authored").glob("*/program.py"),
                key=lambda p: int(p.parent.name),
            )
            program = programs[-1]
            digest = sha256(program)
            shutil.copyfile(program, destination / "generators" / f"{digest}.py")
            if split == "train":
                training_cases.append(case)
            else:
                shutil.copyfile(
                    ROOT / "cases" / f"{task.id}.json",
                    destination / "cases" / f"{task.id}.json",
                )
            lineage.append(
                {
                    "task_id": task.id,
                    "family": case["family"],
                    "seed": case["seed"],
                    "split": split,
                    "generator_sha256": digest,
                    "original_program_path": str(program.relative_to(ROOT)),
                    "task_sha256": hashlib.sha256(line.encode()).hexdigest(),
                }
            )
            validations.append({"task_id": task.id, **validation})
            records.append(
                {
                    "task_id": task.id,
                    "family": case["family"],
                    "seed": case["seed"],
                    "split": split,
                    "intended_use": "training" if split == "train" else "evaluation",
                    "instruction": case["instruction"],
                    "answer_format": case["answer_format"],
                    "output_path": task.output_paths[0],
                    "task_json": line,
                    "case_json": json.dumps(case),
                    "generator_sha256": digest,
                    "validation_json": json.dumps(validation),
                }
            )
        pq.write_table(
            pa.Table.from_pylist(records, schema=SCHEMA),
            destination / "data" / f"{split}.parquet",
        )
        if training_cases:
            (destination / "cases/train.jsonl").write_text(
                "".join(json.dumps(case) + "\n" for case in training_cases)
            )
    for name, rows in [("lineage", lineage), ("validation", validations)]:
        (destination / "metadata" / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    shutil.copyfile(
        ROOT / "reproducibility.json", destination / "metadata/reproducibility.json"
    )
    shutil.copyfile(
        ROOT / "training-summary.json", destination / "metadata/training-summary.json"
    )
    shutil.copyfile(
        ROOT / "training-integration.json",
        destination / "metadata/training-integration.json",
    )
    payload = {
        str(p.relative_to(destination)): sha256(p)
        for p in sorted(destination.rglob("*"))
        if p.is_file()
    }
    write_json(
        destination / "release.json",
        {
            "schema_version": 1,
            "release": "2026-12-03-v2",
            "counts": COUNTS,
            "generator_model": "deepseek/deepseek-v4.1-flash-1017",
            "marin_commit": BASE_COMMIT,
            "taskcompendium_schema": "0.30",
            "docker_image": IMAGE,
            "intended_use": "5,000 training instances; original 60 evaluation and 6 calibration instances held out.",
            "previous_release": read_json(ROOT / "dataset-evaluation.json"),
            "independent_qc": {
                "reference_passes": sum(COUNTS.values()),
                "negative_control_rejections": sum(COUNTS.values()) * 6,
                "uncached_fixture_regeneration_matches": sum(COUNTS.values()),
                "method": "Independent deterministic oracles, executed Docker reference solutions, invalid-submission controls, seeded regeneration.",
                "evidence": "metadata/validation.jsonl",
            },
            "scope": "Taskforge staged SDK with custom validity review; no agentic blind review, solver difficulty band, or Atlas admission.",
            "source_repository": "https://github.com/timodonnell/post-training-data-experiments",
            "files_sha256": payload,
        },
    )
    print(
        json.dumps(
            {"release": str(destination), "counts": COUNTS, "files": len(payload)}
        )
    )


async def verify_release(directory: Path) -> None:
    manifest = read_json(directory / "release.json")
    counts = manifest["counts"]
    assert counts in (COUNTS, {"calibration": 6, "evaluation": 60})
    training_cases = {}
    if "train" in counts:
        training_cases = {
            c["id"]: c
            for line in (directory / "cases/train.jsonl").read_text().splitlines()
            if (c := json.loads(line))
        }
        assert len(training_cases) == counts["train"]
    for member, expected in manifest["files_sha256"].items():
        assert sha256(directory / member) == expected, member
    checked = []
    visible = set()
    programs = {}
    for split, count in counts.items():
        lines = (directory / "taskspec" / f"{split}.jsonl").read_text().splitlines()
        tasks = {t.id: t for line in lines if (t := TaskSpec.model_validate_json(line))}
        assert len(tasks) == count
        records = pq.read_table(directory / "data" / f"{split}.parquet").to_pylist()
        assert len(records) == count and len({r["task_id"] for r in records}) == count
        for row in records:
            task = TaskSpec.model_validate_json(row["task_json"])
            assert task == tasks[row["task_id"]]
            case = (
                training_cases[task.id]
                if split == "train"
                else read_json(directory / "cases" / f"{task.id}.json")
            )
            assert case == json.loads(row["case_json"]) and case["split"] == split
            fields = {k: case[k] for k in Case.model_fields}
            check_instance(case["family"], fields)
            source = directory / "generators" / (row["generator_sha256"] + ".py")
            assert sha256(source) == row["generator_sha256"]
            if row["generator_sha256"] not in programs:
                programs[row["generator_sha256"]] = load_program_source(
                    source.read_text()
                )
            program = programs[row["generator_sha256"]]
            proposal = {k: case[k] for k in ["family", "seed", "split"]}
            regenerated = await program.steps["fixtures"].fn(
                RLEnvBuildContext(task.id, None, LLMPolicy()), proposal
            )
            assert regenerated.model_dump() == fields, task.id
            visible_hash = hashlib.sha256(
                json.dumps(
                    {
                        k: fields[k]
                        for k in (
                            "instruction",
                            "files",
                            "answer_path",
                            "answer_format",
                        )
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            assert visible_hash not in visible, task.id
            visible.add(visible_hash)
            assert row["intended_use"] == (
                "training" if split == "train" else "evaluation"
            )
            validation = json.loads(row["validation_json"])
            assert (
                validation["valid"] and validation["reference"]["reference_reward"] == 1
            )
            assert all(
                v == 0 for v in validation["reference"]["negative_controls"].values()
            )
            checked.append(task.id)
    assert len(set(checked)) == sum(counts.values())
    if "previous_release" in manifest:
        for split, frozen in manifest["previous_release"]["task_files"].items():
            assert sha256(directory / frozen["jsonl"]) == frozen["jsonl_sha256"], split
    print(
        f"Verified checksums, TaskSpec/Parquet identity, independent answers, unique fixtures, and exact regeneration for all {len(checked)} tasks."
    )


def fetch_release() -> None:
    pin = read_json(ROOT / "dataset.json")
    revision = pin["revision"]
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
    destination = ROOT / ".hf-download"
    subprocess.run(
        [
            "hf",
            "download",
            pin["repo_id"],
            "--type",
            "dataset",
            "--revision",
            revision,
            "--local-dir",
            str(destination),
            "--quiet",
        ],
        check=True,
    )
    assert sha256(destination / "release.json") == pin["release_sha256"]
    asyncio.run(verify_release(destination))
    copies = []
    for name in ["taskspec", "cases"]:
        for source in (destination / name).glob("*"):
            if source.suffix == ".jsonl" and name == "cases":
                continue
            target = ROOT / name / source.name
            if target.exists() and target.read_bytes() != source.read_bytes():
                raise ValueError(
                    f"Refusing to overwrite a changed local task: {target}"
                )
            copies.append((source, target))
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    training_cases = destination / "cases/train.jsonl"
    if training_cases.exists():
        cases = [json.loads(line) for line in training_cases.read_text().splitlines()]
        for case in cases:
            target = ROOT / "cases" / (case["id"] + ".json")
            if target.exists() and read_json(target) != case:
                raise ValueError(
                    f"Refusing to overwrite a changed local task: {target}"
                )
        for case in cases:
            write_json(ROOT / "cases" / (case["id"] + ".json"), case)
    print(f"Installed frozen tasks from {pin['repo_id']}@{revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--output", type=Path, default=ROOT / ".hf-release")
    verify = subparsers.add_parser("verify")
    verify.add_argument("directory", type=Path)
    subparsers.add_parser("fetch")
    args = parser.parse_args()
    if args.command == "export":
        export_release(args.output)
    elif args.command == "verify":
        asyncio.run(verify_release(args.directory))
    else:
        fetch_release()
