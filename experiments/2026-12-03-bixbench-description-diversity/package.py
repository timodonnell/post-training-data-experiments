"""Package model-written descriptions while preserving executable task contracts."""

import argparse
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from baseline_runtime import Case, check_instance
from orchestrate import BASELINE, DATA_REVISION, ROOT, digest, read, save, source_tasks
from taskcompendium.models import TaskSpec

DATASET = "bixbench-artifact-completion-diverse"
RELEASE = "2026-12-03-v1"


def transformed(source, record: dict) -> tuple[dict, dict]:
    assert record["task_id"] == source.task_id
    assert record["original_instruction_sha256"] == digest(source.instruction.encode())
    assert record["instruction_sha256"] == digest(record["instruction"].encode())
    review = record["review"]
    assert (
        review["accepted"]
        and review["semantic_equivalence"]
        and review["substantial_rewording"]
    )
    assert not review["issues"]
    response_path = (
        ROOT
        / record["author_directory"]
        / f"call-{record['author_call']:03d}/response.json"
    )
    response = read(response_path)
    model_output = json.loads(response["choices"][0]["message"]["content"])
    emitted = [
        item["instruction"]
        for item in model_output["tasks"]
        if item["task_id"] == source.task_id
    ]
    assert emitted == [record["instruction"]], (
        "Instruction differs from the recorded model output"
    )
    task_id = "bixbench-diverse-" + source.task_id
    task = copy.deepcopy(source.task)
    task["id"] = task_id
    task["context"]["events"][0]["content"] = record["instruction"]
    task["source"] = {
        "dataset": DATASET,
        "revision": RELEASE,
        "row": task_id,
        "importer_revision": RELEASE,
    }
    task["tags"] = [*task["tags"], "model-written-description"]
    TaskSpec.model_validate(task)
    executable = set(task) - {"id", "context", "source", "tags"}
    assert all(task[field] == source.task[field] for field in executable)
    case = {**source.case, "id": task_id, "instruction": record["instruction"]}
    check_instance(source.family, {field: case[field] for field in Case.model_fields})
    return task, case


def package(output: Path, limit: int) -> dict:
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    output.mkdir(parents=True)
    for directory in ["taskspec", "data", "cases", "metadata", "generation"]:
        (output / directory).mkdir()
    tasks = source_tasks()[:limit]
    source_rows = pq.read_table(
        BASELINE / ".hf-verify-training/data/train.parquet"
    ).to_pylist()
    baseline_rows = {row["task_id"]: row for row in source_rows}
    rows, cases, lineage, descriptions = [], [], [], []
    for source in tasks:
        record = read(ROOT / "run/records" / f"{source.task_id}.json")
        task, case = transformed(source, record)
        row = {
            **baseline_rows[source.task_id],
            "task_id": task["id"],
            "instruction": record["instruction"],
            "task_json": json.dumps(task, ensure_ascii=False),
            "case_json": json.dumps(case, ensure_ascii=False),
            "original_task_id": source.task_id,
            "description_provenance_json": json.dumps(record, ensure_ascii=False),
        }
        rows.append(row)
        cases.append(case)
        descriptions.append({**record, "derived_task_id": task["id"]})
        lineage.append(
            {
                "task_id": task["id"],
                "original_task_id": source.task_id,
                "source_repo": "timodonnell/taskforge-artifact-completion",
                "source_revision": DATA_REVISION,
                "source_task_sha256": digest(
                    json.dumps(source.task, sort_keys=True).encode()
                ),
                "derived_task_sha256": digest(
                    json.dumps(task, sort_keys=True).encode()
                ),
                "generator_sha256": row["generator_sha256"],
                "unchanged_executable_contract": True,
            }
        )
    (output / "taskspec/train.jsonl").write_text(
        "".join(row["task_json"] + "\n" for row in rows)
    )
    (output / "cases/train.jsonl").write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    )
    (output / "metadata/lineage.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in lineage)
    )
    (output / "metadata/descriptions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in descriptions)
    )
    pq.write_table(
        pa.Table.from_pylist(rows), output / "data/train.parquet", compression="zstd"
    )
    for split in ["calibration", "evaluation"]:
        for extension, folder in [("jsonl", "taskspec"), ("parquet", "data")]:
            original = (
                BASELINE / ".hf-verify-training" / folder / f"{split}.{extension}"
            )
            destination = output / folder / original.name
            shutil.copyfile(original, destination)
            assert original.read_bytes() == destination.read_bytes()
    shutil.copytree(BASELINE / ".hf-verify-training/generators", output / "generators")
    for path in [ROOT / "prompts.py", ROOT / "orchestrate.py", ROOT / "run/plan.json"]:
        shutil.copyfile(path, output / "generation" / path.name)
    shutil.copyfile(ROOT.parents[1] / "LICENSE", output / "LICENSE")
    summary = {
        "release": RELEASE,
        "dataset": DATASET,
        "counts": {"train": len(tasks), "calibration": 6, "evaluation": 60},
        "family_counts": dict(Counter(source.family for source in tasks)),
        "source_repo": "timodonnell/taskforge-artifact-completion",
        "source_revision": DATA_REVISION,
        "description_authorship": "DeepSeek V4.1 Flash; GLM 5.3 independently reviews every instruction.",
        "orchestrator_authorship": "Orchestration, validation and packaging only; no task instructions written or edited by the orchestrator.",
        "unchanged": "All input resources, tools, environment, output paths, grader, reference program and answer; held-out splits byte-identical.",
        "independent_answer_checks": len(tasks),
        "executable_contract_identity_checks": len(tasks),
        "limitation": "Description diversity within six existing computational templates; no claim of new skill coverage or RL transfer.",
    }
    save(output / "metadata/packaging.json", summary)
    manifest(output)
    return summary


def manifest(output: Path) -> None:
    files = {
        str(path.relative_to(output)): digest(path.read_bytes())
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "release.json"
    }
    save(
        output / "release.json",
        {"schema_version": 1, "release": RELEASE, "files_sha256": files},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    print(json.dumps(package(args.output, args.limit), indent=2))
