import csv
import io
import json
import random
from typing import Any, Dict, List

from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task


def _make_allowed(rng: random.Random, n: int) -> List[str]:
    ids = set()
    while len(ids) < n:
        ids.add(f"S{rng.randint(1000, 9999)}")
    return sorted(ids)


def _make_observations(rng: random.Random, allowed: List[str], n_obs: int) -> List[Dict[str, Any]]:
    rows = []
    for _ in range(n_obs):
        sample = rng.choice(allowed)
        score = rng.randint(0, 100)
        rows.append({"sample": sample, "score": score})
    if len(rows) >= 2:
        dup_sample = rows[0]["sample"]
        rows.append({"sample": dup_sample, "score": rng.randint(0, 100)})
    rng.shuffle(rows)
    return rows


def _compute_answer(allowed: List[str], observations: List[Dict[str, Any]], threshold: int) -> str:
    allowed_set = set(allowed)
    qualifying = set()
    for row in observations:
        if row["sample"] in allowed_set and row["score"] >= threshold:
            qualifying.add(row["sample"])
    return str(len(qualifying))


def _csv_text(rows: List[Dict[str, Any]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=["sample", "score"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return out.getvalue()


def _solution_program() -> str:
    return '''import csv
import json
from pathlib import Path

base = Path("/workspace")
allowed = json.loads((base / "allowed.json").read_text())
threshold = json.loads((base / "query.json").read_text())["threshold"]
allowed_set = set(allowed)
qualifying = set()
with (base / "observations.csv").open(newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        sample = row["sample"]
        score = int(row["score"])
        if sample in allowed_set and score >= threshold:
            qualifying.add(sample)
answer = str(len(qualifying))
out = base / "output" / "answer.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\\n")
    writer.writerow(["answer"])
    writer.writerow([answer])
with out.open(newline="") as f:
    rows = list(csv.reader(f))
assert rows[0] == ["answer"]
assert rows[1] == [answer]
'''


def _build_case(seed: int) -> Case:
    rng = random.Random(seed)

    n_allowed = rng.randint(5, 12)
    allowed = _make_allowed(rng, n_allowed)
    n_obs = rng.randint(n_allowed * 2, n_allowed * 4)
    observations = _make_observations(rng, allowed, n_obs)
    threshold = rng.randint(30, 80)

    answer = _compute_answer(allowed, observations, threshold)

    # Ensure the suite's naive-count invariant holds: naive != answer.
    naive_count = len({r["sample"] for r in observations if r["score"] >= threshold})
    if str(naive_count) == answer:
        extra = f"X{rng.randint(1000, 9999)}"
        observations.append({"sample": extra, "score": 100})
        rng.shuffle(observations)
        answer = _compute_answer(allowed, observations, threshold)
        naive_count = len({r["sample"] for r in observations if r["score"] >= threshold})
        if str(naive_count) == answer:
            extra2 = f"X{rng.randint(10000, 99999)}"
            observations.append({"sample": extra2, "score": 100})
            rng.shuffle(observations)
            answer = _compute_answer(allowed, observations, threshold)

    correct_num = int(answer)
    stale_num = correct_num + rng.choice([-2, -1, 1, 2])
    if stale_num < 0:
        stale_num = correct_num + 3
    stale_answer = str(stale_num)

    allowed_json = json.dumps(allowed, indent=2) + "\n"
    query_json = json.dumps({"threshold": threshold}, indent=2) + "\n"
    observations_csv = _csv_text(observations)
    stale_csv = "answer\n" + stale_answer + "\n"

    instruction = (
        "You are given three input files in /workspace:\n"
        "- /workspace/allowed.json: a JSON list of allowed sample IDs.\n"
        "- /workspace/observations.csv: a CSV with columns sample,score. Some sample IDs may appear in multiple rows.\n"
        "- /workspace/query.json: a JSON object with an integer field threshold.\n\n"
        "Compute the number of DISTINCT allowed sample IDs that have at least one observation with score >= threshold.\n"
        "A sample ID counts only if it appears in allowed.json and has at least one row in observations.csv with score >= threshold.\n"
        "Duplicate rows for the same sample should not be counted multiple times.\n\n"
        "Write the result as a CSV file at /workspace/output/answer.csv with header 'answer' and exactly one data row containing the integer count as a string.\n"
        "The file /workspace/output/answer.csv already exists and contains a well-formatted but WRONG answer from an earlier run. "
        "You must overwrite it with the correct answer.\n"
    )

    files = {
        "allowed.json": allowed_json,
        "observations.csv": observations_csv,
        "query.json": query_json,
        "output/answer.csv": stale_csv,
    }

    return Case(
        instruction=instruction,
        files=files,
        answer_path="output/answer.csv",
        answer_format="csv",
        answer=answer,
        solution=_solution_program(),
    )


def _naive_count(case: Case) -> str:
    rows = list(csv.DictReader(io.StringIO(case.files["observations.csv"])))
    threshold = json.loads(case.files["query.json"])["threshold"]
    return str(sum(int(r["score"]) >= threshold for r in rows))


def _distinct_count(case: Case) -> str:
    rows = list(csv.DictReader(io.StringIO(case.files["observations.csv"])))
    threshold = json.loads(case.files["query.json"])["threshold"]
    return str(len({r["sample"] for r in rows if int(r["score"]) >= threshold}))


def _row_join_count(case: Case) -> str:
    allowed = set(json.loads(case.files["allowed.json"]))
    rows = list(csv.DictReader(io.StringIO(case.files["observations.csv"])))
    threshold = json.loads(case.files["query.json"])["threshold"]
    return str(sum(1 for r in rows if r["sample"] in allowed and int(r["score"]) >= threshold))


def _invariants_ok(case: Case) -> bool:
    if _naive_count(case) == case.answer:
        return False
    if _distinct_count(case) == case.answer:
        return False
    if _row_join_count(case) == case.answer:
        return False
    return True


@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    seed = proposal["seed"]
    case = _build_case(seed)
    for attempt in range(500):
        if _invariants_ok(case):
            return case
        case = _build_case(seed + (attempt + 1) * 100003)
    return case


@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)


PROGRAM = rl_env_build_program(fixtures, sink=task)
