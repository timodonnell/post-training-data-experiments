"""Shared independent reward/oracle support for the Taskforge experiment."""
import json
from pathlib import Path
from pydantic import BaseModel, ConfigDict
from taskcompendium.models import TaskSpec
from validation import check_instance, task_spec

ROOT = Path(__file__).resolve().parent


class Case(BaseModel):
    model_config = ConfigDict(extra='forbid')
    instruction: str
    files: dict[str, str]
    answer_path: str
    answer_format: str
    answer: str
    solution: str

def make_task(context, proposal: dict, fixtures: Case) -> TaskSpec:
    case = fixtures.model_dump()
    check_instance(proposal['family'], case)
    case.update(id=context.workpiece_id, family=proposal['family'], seed=proposal['seed'], split=proposal['split'])
    destination = ROOT / 'cases' / (context.workpiece_id + '.json')
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(case, indent=2))
    task = task_spec(case)
    source = task.source.model_copy(update={'dataset': 'taskforge-artifact-completion', 'revision': '2026-12-02-v1'})
    return task.model_copy(update={'source': source})
