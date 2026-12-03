"""Replay stranded write programs as executable calls in fresh fixtures, separately from primary scores."""
import asyncio
import dataclasses
import json
import re
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.test_support import ReplayModel
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.shell import ShellToolConfig
from taskforge.spec.draft import TOOL_HARNESS
from support import ROOT
from validation import FACTORY
from evaluate import spec_for, json_default

async def main():
    summaries=[]
    tasks = {task.id: task for line in (ROOT / "taskspec/evaluation.jsonl").read_text().splitlines()
             if (task := TaskSpec.model_validate_json(line))}
    for path in sorted((ROOT/'evaluation/mochi').glob('replace_stale-51*/summary.json')):
        row=json.loads(path.read_text())
        if row['reward']==1 or '<tool_call>' not in row['final_reasoning']:continue
        envelopes=re.findall(r'<tool_call>(.*?)</tool_call>',row['final_reasoning'],re.DOTALL)
        calls=[]
        for i,envelope in enumerate(envelopes):
            value=json.loads(envelope)
            assert value['name']=='bash' and isinstance(value['arguments']['command'],str)
            calls.append({'id':f'counterfactual-{i}','type':'function','function':{'name':value['name'],'arguments':json.dumps(value['arguments'])}})
        task=tasks[row['id']]
        model=ReplayModel([{'role':'assistant','content':'','tool_calls':calls},{'role':'assistant','content':'Replay complete.'}])
        engine=RolloutEngine({'docker':FACTORY},{TOOL_HARNESS:ShellHarness(command_timeout=10,shell_tool=ShellToolConfig(name='bash'))})
        result=await engine.run_task(spec_for(task),model.complete,run_id='counterfactual-'+row['id'])
        destination=ROOT/'counterfactual'/row['id'];destination.mkdir(parents=True,exist_ok=True)
        (destination/'result.json').write_text(json.dumps(dataclasses.asdict(result),default=json_default,indent=2))
        (destination/'source-envelopes.json').write_text(json.dumps(envelopes,indent=2))
        summaries.append({'id':row['id'],'primary_reward':row['reward'],'fresh_fixture_replay_reward':result.grade.reward,
                          'calls_replayed':len(calls),'new_model_inference':False,
                          'scope':'Replay only the stranded command, then a synthetic final stop. This is not a rerun with a fixed server parser.'})
    (ROOT/'counterfactual-summary.json').write_text(json.dumps(summaries,indent=2))
    print(json.dumps(summaries,indent=2))

if __name__=='__main__':asyncio.run(main())
