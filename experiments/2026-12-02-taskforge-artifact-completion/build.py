"""Generate new programs and tasks with Taskforge's staged coordinator."""
import argparse
import ast
import asyncio
import hashlib
import json
from pathlib import Path
from pydantic import BaseModel, Field
from taskforge.llm.policy import LLMPolicy
from taskforge.stage20_triage.verdict import TriageDecision
from taskforge.stage30_author.author import AuthoredProgram
from taskforge.stage30_author.loader import load_program_source
from taskforge.stage40_build_with_program.run import run_build
from taskforge.stage40_build_with_program.step_store import model_digest
from taskforge.stage60_review.decision import Accept, BandOutcome, Modify
from taskforge.stage_coordinator.coordinator import StageCoordinator, WorkpieceBudget, run_workpiece
from taskforge.stage_coordinator.event_log import InMemoryEventLog, JsonEventStore
from taskforge.stage_coordinator.stage_functions import StageFunctions
from support import ROOT, Case
from client import OpenRouterClient
from briefs import FAMILIES
from credentials import api_key
from validation import validate_case

POLICY = LLMPolicy(max_tokens=16000, temperature=0.6, max_continuations=0)
PROMPT = '''Author a NEW small Taskforge build program for an artifact-completion RL environment.
Your entire reply is a JSON object with one source field containing a complete Python module.
Use these exact Taskforge interfaces:
from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task
@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    # Pure seeded fixture generation here. seed = proposal['seed']; use random.Random(seed).
    return Case(instruction=..., files=..., answer_path=..., answer_format=..., answer=..., solution=...)
@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)
PROGRAM = rl_env_build_program(fixtures, sink=task)

Case fields: instruction (task with absolute /workspace paths), files (dict relative path -> text),
answer_path (relative output path), answer_format ('xml','json','csv'), answer (RAW semantic STRING, not formatted),
solution (a standalone stdlib Python program that computes from files and writes the output then reads it back).
make_task is supplied: it independently checks the answer and assembles a FILE TaskSpec with a private verifier.
You author the actual fixture data, task instructions, expected answer computation, and reference solution.
Do not import previous generators. Use only stdlib random,json,csv,io,hashlib,string,math,fractions,xml.sax.saxutils,
dataclasses,typing plus the imports listed above. No file/network I/O in generation, no globals mutated, no eval/exec.
No filesystem imports in the outer module; the solution STRING may use pathlib/os. Do not call the model in a step.
Do not use 'from __future__ import annotations'. Type annotations must be actual types, not string references.
All randomness comes from random.Random(proposal['seed']). Sort sets before iteration.
The solution must read input files at runtime, never embed answers or seeds. Python stdlib only.
Output parents initially absent, except stale-answer cases. No grader/oracle/solution in visible files.
Vary sample IDs, values and output paths over seeds. Do not reveal seeds in visible data or instructions.
XML is one <answer> element with escaped text, no attributes/children. JSON is exactly {'answer': STRING}.
CSV is header answer and one data row with one string field. Correct answer is always a STRING.
Explicitly state exact file path, format, calculation/tiebreak rules. Chat-only answers do not submit files.
Keep tasks simple and solvable in 2-6 tool calls. Preserve the exact input filename/column interfaces in the family brief.
Use 1 fixture step and 1 task sink as above; helpers are allowed. Keep source under 180 lines.
'''

class ProgramSubmission(BaseModel):
    source: str = Field(description='Complete Python module for the new Taskforge build program.')

def checked_load(source):
    tree = ast.parse(source)
    allowed = {'random','json','csv','io','hashlib','string','math','fractions','xml.sax.saxutils','dataclasses','typing',
               'support','taskforge.stage30_author.program','taskforge.stage40_build_with_program.context','taskcompendium.models'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(item.name in allowed for item in node.names), 'unapproved import'
        if isinstance(node, ast.ImportFrom):
            assert node.module in allowed, 'unapproved import'
        if isinstance(node, ast.Call) and isinstance(node.func,ast.Name):
            assert node.func.id not in {'eval','exec','open','compile','__import__'}, 'unexpected outer I/O or code execution'
    return load_program_source(source)

async def triage(proposal):
    assert proposal['family'] in FAMILIES and isinstance(proposal['seed'],int)
    return TriageDecision.ACCEPT

async def validate(draft):
    case = json.loads((ROOT/'cases'/f'{draft.task.id}.json').read_text())
    try:
        result = await validate_case(case,asyncio.Semaphore(1))
        return {'valid':True,'reference':result,'calibration_band':'not_applied','note':'Task validity only; model scores do not filter the cohort.'}
    except (AssertionError,RuntimeError) as error:
        return {'valid':False,'failure':str(error)}

async def review(summary):
    return Accept(BandOutcome.IN_BAND) if summary['valid'] else Modify((summary['failure'],))

async def family_run(family, seeds, key, semaphore):
    async with semaphore:
        provenance=ROOT/'authoring'/family
        provenance.mkdir(parents=True,exist_ok=True)
        client=OpenRouterClient(key,provenance)
        client.count=len(list(provenance.glob('call-*')))
        authored=ROOT/'programs'/f'{family}.py'
        authored.parent.mkdir(exist_ok=True)
        revisions=0
        async def author(proposal, revision):
            nonlocal revisions
            if authored.exists() and revision is None:
                source=authored.read_text()
            else:
                revisions+=1
                if revisions>4:
                    raise RuntimeError('Four authoring revisions exhausted')
                messages=[{'role':'system','content':PROMPT},{'role':'user','content':FAMILIES[family]}]
                if revision is not None and authored.exists():
                    messages += [{'role':'assistant','content':json.dumps({'source':authored.read_text()})},
                                 {'role':'user','content':'Repair this concrete validation/build failure and return the full module: '+revision.detail}]
                result=await client.complete_structured(messages,ProgramSubmission,POLICY)
                source=result.value.source
                checked_load(source)
                authored.write_text(source)
            return AuthoredProgram(checked_load(source),source)
        stages=StageFunctions(triage,author,checked_load,run_build,validate,review)
        coordinator=StageCoordinator(stages,WorkpieceBudget(3,0),ROOT/'taskforge',JsonEventStore(ROOT/'taskforge'),
                                     client,POLICY,model_digest(client,POLICY))
        results=[]
        try:
            for seed in seeds:
                workpiece=f'{family}-{seed}'
                proposal={'family':family,'seed':seed,'split':'calibration' if seed==4100 else 'evaluation'}
                terminal=await run_workpiece(coordinator,workpiece,proposal,InMemoryEventLog())
                results.append({'id':workpiece,'terminal':str(terminal)})
                print(json.dumps(results[-1]),flush=True)
        finally:
            await client.http.aclose()
        return results

async def main(mode,family):
    key=api_key()
    seeds=[4100] if mode=='calibrate' else list(range(5100,5110))
    semaphore=asyncio.Semaphore(2)
    results=await asyncio.gather(*(family_run(f,seeds,key,semaphore) for f in ([family] if family else FAMILIES)))
    (ROOT/f'build-{mode}.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['calibrate','evaluation']);p.add_argument('--family',choices=FAMILIES)
    args=p.parse_args();asyncio.run(main(args.mode,args.family))
