"""Archive model requests, responses and validation evidence without credentials."""

import argparse
import gzip
import json
import shutil
from collections import Counter
from pathlib import Path

from orchestrate import ROOT, read, save
from package import manifest


def export_evidence(release: Path) -> dict:
    counts = Counter()
    usage = Counter()
    cost = 0.0
    archive = release / "metadata/model-exchanges.jsonl.gz"
    with gzip.open(archive, "wt") as output:
        for request_path in sorted((ROOT / "run").glob("**/call-*/request.json")):
            response_path = request_path.with_name("response.json")
            request = read(request_path)
            if (
                "Authorization" in request
                or "api_key" in request
                or "headers" in request
            ):
                raise ValueError(f"Credential-bearing request: {request_path}")
            response = read(response_path) if response_path.exists() else None
            model = request["model"]
            counts[model] += 1
            if response and "usage" in response:
                tokens = response["usage"]
                for key in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                    usage[f"{model}/{key}"] += tokens.get(key, 0)
                cost += tokens.get("cost", 0) or 0
            output.write(
                json.dumps(
                    {
                        "path": str(request_path.parent.relative_to(ROOT)),
                        "request": request,
                        "response": response,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    for path in sorted((ROOT / "run/configs").glob("*.json")):
        destination = release / "generation/configs" / path.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, destination)
    for name in [
        "diversity-5000.json",
        "near-duplicates-5000.json",
        "solver-validation-60.json",
    ]:
        shutil.copyfile(ROOT / "run" / name, release / "metadata" / name)
    for name in ["client.py", "evaluate.py"]:
        from_path = ROOT.parent / "2026-12-02-taskforge-artifact-completion" / name
        shutil.copyfile(from_path, release / "generation" / name)
    for name in [
        "analyze.py",
        "package.py",
        "provenance.py",
        "evaluate_sample.py",
        "baseline_runtime.py",
    ]:
        shutil.copyfile(ROOT / name, release / "generation" / name)
    with gzip.open(release / "metadata/solver-exchanges.jsonl.gz", "wt") as output:
        for path in sorted(
            (ROOT / "evaluation/deepseek").glob("*/http-exchanges.json")
        ):
            output.write(
                json.dumps({"task_id": path.parent.name, "exchanges": read(path)})
                + "\n"
            )
    summary = {
        "requests_by_model": dict(counts),
        "tokens_by_model": dict(usage),
        "reported_generation_and_review_cost_usd": cost,
        "includes": "Planner, all author/reviewer requests, failures and repair attempts; solver exchanges in a separate archive.",
        "credentials": "Authorization headers and API keys are not recorded.",
    }
    save(release / "metadata/model-usage.json", summary)
    manifest(release)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_evidence(args.release), indent=2))
