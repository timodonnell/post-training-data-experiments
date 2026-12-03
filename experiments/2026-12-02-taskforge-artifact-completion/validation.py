"""Build, independently check, export, and exercise model-authored task factories."""

import asyncio
import csv
import io
import json
import tempfile
from fractions import Fraction
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import escape

from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.machine import Command, DockerImage, MachineSpec, NetworkPolicy
from taskcompendium.models import AnswerType, PlainText, Source
from taskforge.spec.draft import assemble, file, grader_environment, python_grader, requirements

from grader import grade_text

ROOT = Path(__file__).resolve().parent

IMAGE = "python@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e"
FACTORY = DockerMachineFactory()


async def new_machine():
    return await FACTORY.create(MachineSpec(source=DockerImage(IMAGE), workdir="/workspace",
                                           network=NetworkPolicy.DENY, memory_mb=256, cpus=1))


def csv_rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def oracle(family: str, files: dict[str, str]) -> str:
    """Compute the target independently of the model's expected value and solution."""
    if family == "commit_result":
        value = json.loads(files["result.json"])
        return f"{value['sample_id']}:{value['value']}"
    if family == "filtered_aggregate":
        cohort = json.loads(files["query.json"])["cohort"]
        return str(sum(int(row["value"]) for row in csv_rows(files["measurements.csv"])
                       if row["cohort"] == cohort and row["include"] == "yes"))
    if family == "recover_script":
        rows = csv_rows(files["measurements.csv"])
        return min(rows, key=lambda row: (-Fraction(int(row["before"]) - int(row["after"]), int(row["before"])), row["sample"]))["sample"]
    if family == "replace_stale":
        allowed = set(json.loads(files["allowed.json"]))
        threshold = int(json.loads(files["query.json"])["threshold"])
        return str(len({row["sample"] for row in csv_rows(files["observations.csv"])
                        if row["sample"] in allowed and int(row["score"]) >= threshold}))
    if family == "quoted_paths":
        query = json.loads(files["query.json"])
        rows = [row for row in csv_rows(files[query["input_path"]]) if row["sample"] == query["sample"]]
        assert len(rows) == 1
        return rows[0]["text"]
    if family == "finish_after_noise":
        kind = json.loads(files["query.json"])["kind"]
        return str(sum(int(row["value"]) for line in files["events.jsonl"].splitlines()
                       if (row := json.loads(line))["kind"] == kind))
    raise ValueError(family)


def answer_text(answer_format: str, answer: str) -> str:
    if answer_format == "xml":
        return "<answer>" + escape(answer) + "</answer>\n"
    if answer_format == "json":
        return json.dumps({"answer": answer}) + "\n"
    if answer_format == "csv":
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerows([["answer"], [answer]])
        return stream.getvalue()
    raise ValueError(answer_format)


def check_instance(family: str, case: dict) -> None:
    assert set(case) == {"instruction", "files", "answer_path", "answer_format", "answer", "solution"}
    for path in [*case["files"], case["answer_path"]]:
        parsed = PurePosixPath(path)
        assert not parsed.is_absolute() and ".." not in parsed.parts and str(parsed) == path
    assert oracle(family, case["files"]) == case["answer"], "independent oracle disagrees"
    assert "/workspace/" + case["answer_path"] in case["instruction"]
    assert grade_text(case["files"].get(case["answer_path"]), case["answer_format"], case["answer"])["reward"] == 0
    if family != "replace_stale":
        assert case["answer_path"] not in case["files"], "initial answer must be absent"
    else:
        assert case["answer_path"] in case["files"], "stale-answer fixture missing"
    if family == "recover_script":
        rows = csv_rows(case["files"]["measurements.csv"])
        wrong = min(rows, key=lambda row: (-(int(row["before"]) - int(row["after"])), row["sample"]))["sample"]
        assert wrong != case["answer"], "absolute/proportional shortcut accidentally correct"
    if family == "replace_stale":
        rows = csv_rows(case["files"]["observations.csv"])
        threshold = json.loads(case["files"]["query.json"])["threshold"]
        allowed = set(json.loads(case["files"]["allowed.json"]))
        assert str(sum(r["sample"] in allowed and int(r["score"]) >= threshold for r in rows)) != case["answer"]
        assert str(len({r["sample"] for r in rows if int(r["score"]) >= threshold})) != case["answer"]


def task_spec(case: dict):
    output_path = "/workspace/" + case["answer_path"]
    grader = python_grader((ROOT / "grader.py").read_text(),
                           {"expected": case["answer"], "answer_format": case["answer_format"], "answer_path": output_path},
                           environment=grader_environment(IMAGE), answer_path=None, timeout=10)
    return assemble(case["id"], case["instruction"], AnswerType.FILE, PlainText(), grader,
                    Source(dataset="artifact-completion-pilot", revision="v1", row=case["id"], importer_revision="v1"),
                    environment=requirements(image=IMAGE),
                    files=[file("workspace/" + path, content) for path, content in case["files"].items()],
                    output_paths=[output_path], tags=(case["family"], case["split"], "artifact-completion"))


async def populate(machine, case: dict) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        workspace = Path(temporary) / "workspace"
        workspace.mkdir()
        for path, content in case["files"].items():
            destination = workspace / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content)
        await machine.upload(workspace, "/workspace")


async def submitted_text(machine, path: str) -> str | None:
    code = "import pathlib,json; p=pathlib.Path(" + repr("/workspace/" + path) + "); print(json.dumps(p.read_text() if p.is_file() and not p.is_symlink() and p.stat().st_size<=65536 else None))"
    result = await machine.run(Command(argv=("python3", "-c", code), timeout=10, output_limit_bytes=128 * 1024))
    if result.exit_code:
        raise RuntimeError(result.stderr.decode())
    return json.loads(result.stdout)


async def validate_case(case: dict, semaphore: asyncio.Semaphore) -> dict:
    async with semaphore:
        machine = await new_machine()
        try:
            await populate(machine, case)
            before = grade_text(await submitted_text(machine, case["answer_path"]), case["answer_format"], case["answer"])
            assert before["reward"] == 0
            result = await machine.run(Command(argv=("python3", "-c", case["solution"]), timeout=10, output_limit_bytes=65536))
            if result.exit_code:
                raise RuntimeError(f"{case['id']}: {result.stderr.decode()}")
            text = await submitted_text(machine, case["answer_path"])
            after = grade_text(text, case["answer_format"], case["answer"])
            assert after["reward"] == 1, (case["id"], text, after)
            controls = {
                "missing_file": None,
                "empty_file": "",
                "chat_only_or_wrong_path": None,
                "malformed_file": "This is my answer: " + case["answer"],
                "well_formed_wrong_answer": answer_text(case["answer_format"], "WRONG_" + case["answer"]),
                "extra_document": text + text,
            }
            rewards = {name: grade_text(value, case["answer_format"], case["answer"])["reward"] for name, value in controls.items()}
            assert not any(rewards.values()), (case["id"], rewards)
            return {"id": case["id"], "reference_reward": 1, "initial_reward": 0, "negative_controls": rewards}
        finally:
            await machine.close()
