"""Paired model evaluation on frozen Taskforge tasks with identical Bash tools and budgets."""
import argparse
import asyncio
import base64
import dataclasses
import json
import time
from pathlib import Path
import httpx
import openai
from iris.cli.connect import connect_controller
from rigging.connect import proxy_path
from rolloutengine.chat import ChatModel
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import TraceMode, GradedRolloutInterrupted, GradedRollout
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.shell import ShellToolConfig
from taskforge.spec.draft import TOOL_HARNESS, lower, machine, MachineLimits, rollout_limits
from support import ROOT
from validation import FACTORY
from briefs import MODEL as DEEPSEEK
from credentials import api_key
from controls import replay

ENDPOINT='/serve/inference-2b1910bfe451478c94dfd5472f5e1859'
CHECKPOINT='s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1'
LIMITS=rollout_limits(max_turns=16, model_turn_timeout=180, tool_turn_timeout=20, total_turn_timeout=360,
                      attempt_timeout=420, verifier_timeout=30, cleanup_timeout=20)
SETTINGS=machine(startup_timeout=45,cleanup_timeout=20,limits=MachineLimits(cpus=1,memory_mb=256))

def json_default(v):
    if isinstance(v,bytes): return {'base64':base64.b64encode(v).decode()}
    raise TypeError(type(v).__name__)

def spec_for(task):
    return lower(task,task_machine=SETTINGS,verifier_machine=SETTINGS,limits=LIMITS,
                 factories={'docker':FACTORY}).model_copy(update={'trace':TraceMode.MESSAGES})

async def one(task, label, connection, semaphore, mode='model', output_root: Path = ROOT):
    async with semaphore:
        destination=output_root/'evaluation'/label/task.id
        destination.mkdir(parents=True,exist_ok=True)
        if (destination/'summary.json').exists():
            return json.loads((destination/'summary.json').read_text())
        spec=spec_for(task)
        (destination/'rollout-spec.json').write_text(spec.model_dump_json(indent=2))
        engine=RolloutEngine({'docker':FACTORY},{TOOL_HARNESS:ShellHarness(command_timeout=10,shell_tool=ShellToolConfig(name='bash'))})
        exchanges=[]
        async def capture(response):
            await response.aread()
            content=response.text
            try: payload=json.loads(content)
            except json.JSONDecodeError: payload={'raw_body':content}
            exchanges.append({'request':json.loads(response.request.content),'http_status':response.status_code,'response':payload})
            (destination/'http-exchanges.json').write_text(json.dumps(exchanges,indent=2))
        started=time.time()
        error=None
        result=None
        try:
            if mode!='model':
                case=json.loads((output_root/'cases'/f'{task.id}.json').read_text())
                model=replay(case,mode)
                for message in model.messages:
                    for call in message.get('tool_calls',[]): call['function']['name']='bash'
                result=await engine.run_task(spec,model.complete,run_id=label+'-'+task.id)
            else:
                base_url,headers,model_id=connection
                extra={'temperature':0.0}
                if label=='mochi':
                    extra.update(chat_template_kwargs={'enable_thinking':True},return_token_ids=True,return_prompt_text=True)
                else:
                    extra.update(reasoning={'enabled':True},provider={'data_collection':'deny','require_parameters':True})
                async def authenticate(request):
                    request.headers.pop('authorization',None)
                    request.headers.update(headers)
                async with httpx.AsyncClient(event_hooks={'request':[authenticate],'response':[capture]},timeout=200) as http:
                    async with openai.AsyncOpenAI(base_url=base_url,api_key='set-by-request-hook',http_client=http,max_retries=0) as client:
                        model=ChatModel(client,model_id,max_tokens=16384,context_window=131072,extra_body=extra)
                        result=await engine.run_task(spec,model,run_id=label+'-'+task.id)
        except GradedRolloutInterrupted as failure:
            result=GradedRollout(failure.rollout, failure.grade)
            error=str(failure)
        except Exception as failure:
            error=f'{type(failure).__name__}: {failure}'
        if result is not None:
            (destination/'result.json').write_text(json.dumps(dataclasses.asdict(result),default=json_default,indent=2))
            turns=[s.turn for c in result.rollout.conversations for s in c.steps]
            last=turns[-1] if turns else None
            summary={'id':task.id,'family':task.id.rsplit('-',1)[0],'model':label,'reward':result.grade.reward,
                     'grade_status':str(result.grade.status),'grade_detail':result.grade.detail,'grade_error':result.grade.error,
                     'stop_reason':result.rollout.stop_reason,'model_turns':len(turns),
                     'outputs':list(result.rollout.outputs),'failure':error,
                     'prompt_tokens':sum(t.usage.prompt_tokens for t in turns if t.usage),
                     'completion_tokens':sum(t.usage.completion_tokens for t in turns if t.usage),
                     'final_content':last.message.get('content','') if last else '',
                     'final_reasoning':last.metadata.get('reasoning','') if last else '',
                     'final_tool_calls':last.message.get('tool_calls',[]) if last else []}
        else:
            summary={'id':task.id,'family':task.id.rsplit('-',1)[0],'model':label,'reward':None,'failure':error}
        summary['elapsed_seconds']=time.time()-started
        (destination/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps({k:summary.get(k) for k in ['id','model','reward','stop_reason','model_turns','failure']}),flush=True)
        return summary

async def run(args, mochi):
    split = 'calibration' if args.calibration else 'evaluation'
    path = ROOT / 'taskspec' / (split + '.jsonl')
    tasks = [TaskSpec.model_validate_json(line) for line in path.read_text().splitlines()]
    expected = 6 if args.calibration else 60
    assert len(tasks) == expected and len({task.id for task in tasks}) == expected
    if args.limit:
        tasks = tasks[:args.limit]
    connections = {'mochi': mochi}
    if not args.controls and args.model in ('both', 'deepseek'):
        connections['deepseek'] = ('https://openrouter.ai/api/v1', {'Authorization': 'Bearer ' + api_key()}, DEEPSEEK)
    if args.controls:
        semaphore=asyncio.Semaphore(4)
        jobs=[one(task,mode,None,semaphore,mode) for task in tasks for mode in ['reference','chat_only','wrong_path','literal_tool_markup']]
    else:
        semaphore=asyncio.Semaphore(4)
        models=['mochi','deepseek'] if args.model=='both' else [args.model]
        jobs=[one(task,label,connections[label],semaphore) for task in tasks for label in models]
    results=await asyncio.gather(*jobs)
    name='controls' if args.controls else ('calibration' if args.calibration else 'paired')
    (ROOT/f'evaluation-{name}.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['both','mochi','deepseek'],default='both')
    p.add_argument('--calibration',action='store_true');p.add_argument('--controls',action='store_true');p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.controls or args.model=='deepseek':
        asyncio.run(run(args,None))
    else:
        with connect_controller(cluster_name='marin') as controller:
            base=controller.url.rstrip('/')+proxy_path(ENDPOINT)+'/v1'
            headers=controller.credentials.headers()
            response=httpx.get(base+'/models',headers=headers,timeout=30);response.raise_for_status()
            models=response.json();assert models['data'][0]['root']==CHECKPOINT,models
            (ROOT/'mochi-models.json').write_text(json.dumps(models,indent=2))
            (ROOT/'evaluation-config.json').write_text(json.dumps({'mochi_endpoint':ENDPOINT,'mochi_checkpoint':CHECKPOINT,'deepseek_model':DEEPSEEK,'harness':'RolloutEngine ShellHarness, one bash tool','temperature':0,'max_output_tokens':16384,'limits':LIMITS.model_dump(),'reasoning':'enabled on both models','sampling':'one attempt per frozen task per model','selection':'all valid tasks; no model-performance filtering'},indent=2))
            asyncio.run(run(args,(base,headers,models['data'][0]['id'])))
