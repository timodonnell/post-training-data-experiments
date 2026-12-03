"""Exercise new training TaskSpecs through the complete rollout and private grader."""

import asyncio
import json

from taskcompendium.models import TaskSpec

from dataset import write_json
from evaluate import one
from support import ROOT


async def main() -> None:
    tasks = [
        TaskSpec.model_validate_json(line)
        for line in (ROOT / "taskspec/train.jsonl").read_text().splitlines()
    ]
    families = {}
    for task in tasks:
        family = task.id.rsplit("-", 1)[0]
        families.setdefault(family, []).append(task)
    selected = [task for group in families.values() for task in (group[0], group[-1])]
    semaphore = asyncio.Semaphore(4)
    results = await asyncio.gather(
        *(
            one(task, "training-" + mode, None, semaphore, mode)
            for task in selected
            for mode in ("reference", "chat_only", "wrong_path", "literal_tool_markup")
        )
    )
    for result in results:
        assert result["failure"] is None, result
        expected = float(result["model"] == "training-reference")
        assert result["reward"] == expected, result
    summary = {
        "tasks": len(selected),
        "controls": len(results),
        "passed": len(results),
        "reference_passes": sum(r["reward"] == 1 for r in results),
        "negative_control_rejections": sum(r["reward"] == 0 for r in results),
        "task_ids": [task.id for task in selected],
        "method": "First and last training seed per family, using RolloutEngine, ShellHarness, Docker and private verifier.",
        "results": [
            {
                key: r[key]
                for key in (
                    "id",
                    "model",
                    "reward",
                    "stop_reason",
                    "model_turns",
                    "failure",
                )
            }
            for r in results
        ],
    }
    write_json(ROOT / "training-integration.json", summary)
    print(json.dumps({key: summary[key] for key in ("tasks", "controls", "passed")}))


if __name__ == "__main__":
    asyncio.run(main())
