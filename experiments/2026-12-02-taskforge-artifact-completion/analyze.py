"""Check pairing, summarize all attempts, and preserve per-turn diagnostics."""
import base64
import collections
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MODELS=['mochi','deepseek']

def wilson(k,n):
    z=1.959963984540054
    p=k/n
    denominator=1+z*z/n
    center=(p+z*z/(2*n))/denominator
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [center-radius,center+radius]

rows=[]
turn_rows=[]
for model in MODELS:
    for path in sorted((ROOT/'evaluation'/model).glob('*-51*/summary.json')):
        row=json.loads(path.read_text())
        result=json.loads((path.parent/'result.json').read_text())
        row['artifact_present']=bool(result['rollout']['outputs'])
        row['has_literal_call_in_final']= '<tool_call>' in (row.get('final_content','')+row.get('final_reasoning',''))
        exchanges=json.loads((path.parent/'http-exchanges.json').read_text())
        costs=[x['response'].get('usage',{}).get('cost') for x in exchanges]
        row['api_cost_usd']=sum(costs) if costs and all(c is not None for c in costs) else None
        row['parsed_call_count']=sum(len(step['turn']['message'].get('tool_calls',[])) for c in result['rollout']['conversations'] for step in c['steps'])
        commands=[]
        for c in result['rollout']['conversations']:
            for step in c['steps']:
                commands.extend((call['function']['name'],call['function']['arguments']) for call in step['turn']['message'].get('tool_calls',[]))
        row['max_identical_call_repetitions']=max(collections.Counter(commands).values(),default=0)
        row['clean_completion']=row['reward']==1 and row['stop_reason']=='stop' and row['failure'] is None
        row['tool_error_observations']=[]
        for conversation in result['rollout']['conversations']:
            for step in conversation['steps']:
                for obs in step['transition']['observations']:
                    content=obs.get('content','')
                    try:
                        observation=json.loads(content)
                    except (json.JSONDecodeError,TypeError):
                        observation={}
                    if observation.get('exit_code',0)!=0 or 'Traceback (most recent call last)' in str(content):
                        row['tool_error_observations'].append(content)
        for i,exchange in enumerate(exchanges):
            response=exchange['response']
            choice=response.get('choices',[{}])[0]
            usage=response.get('usage',{})
            message=choice.get('message',{})
            turn_rows.append({'id':row['id'],'model':model,'turn':i+1,'http_status':exchange['http_status'],
                              'finish_reason':choice.get('finish_reason'),'prompt_tokens':usage.get('prompt_tokens'),
                              'completion_tokens':usage.get('completion_tokens'),'reasoning_chars':len(message.get('reasoning') or ''),
                              'tool_calls':len(message.get('tool_calls') or []),
                              'raw_prompt_ids':len(response.get('prompt_token_ids') or []),'raw_output_ids':len(choice.get('token_ids') or [])})
        rows.append(row)
assert collections.Counter(r['model'] for r in rows)=={'mochi':60,'deepseek':60}, 'Evaluation is incomplete'
lookup={(r['model'],r['id']):r for r in rows}
ids=sorted({r['id'] for r in rows})
assert len(ids)==60
pairs=[]
for task_id in ids:
    requests=[]
    for model in MODELS:
        request=json.loads((ROOT/'evaluation'/model/task_id/'http-exchanges.json').read_text())[0]['request']
        requests.append({k:request[k] for k in ['messages','tools','temperature','max_tokens']})
    assert requests[0]==requests[1],task_id
    pairs.append({'id':task_id,'family':task_id.rsplit('-',1)[0],
                  **{m:lookup[m,task_id]['reward'] for m in MODELS},
                  'identical_initial_messages_tools_and_budget':True,
                  'shared_request_sha256':hashlib.sha256(json.dumps(requests[0],sort_keys=True).encode()).hexdigest()})
summary={'models':{},'families':{},'paired_outcomes':dict(collections.Counter(str((p['mochi'],p['deepseek'])) for p in pairs)),
         'task_count':60,'attempt_count':120,'pairing_verified':True,
         'note':'One attempt per model/task. Seeded instances share six templates; intervals do not measure transfer across task families.'}
for model in MODELS:
    selected=[r for r in rows if r['model']==model]
    correct=sum(r['reward']==1 for r in selected)
    summary['models'][model]={'correct':correct,'total':len(selected),'accuracy':correct/len(selected),
       'descriptive_wilson_95_interval':wilson(correct,len(selected)),
       'clean_completions':sum(r['clean_completion'] for r in selected),
       'correct_but_turn_limited':sum(r['reward']==1 and r['stop_reason']=='max_turns' for r in selected),
       'missing_artifacts':sum(not r['artifact_present'] for r in selected),
       'ungraded':sum(r['reward'] is None for r in selected),
       'infrastructure_failures':sum(r['failure'] is not None for r in selected),
       'mean_model_turns':statistics.mean(r['model_turns'] for r in selected),
       'mean_completion_tokens':statistics.mean(r['completion_tokens'] for r in selected),
       'mean_elapsed_seconds':statistics.mean(r['elapsed_seconds'] for r in selected),
       'total_completion_tokens':sum(r['completion_tokens'] for r in selected),
       'stop_reasons':dict(collections.Counter(r['stop_reason'] for r in selected)),
       'reported_api_cost_usd':sum(r['api_cost_usd'] for r in selected) if all(r['api_cost_usd'] is not None for r in selected) else None}
for family in sorted({r['family'] for r in rows}):
    summary['families'][family]={m:{'correct':sum(r['reward']==1 for r in rows if r['family']==family and r['model']==m),
        'clean_completions':sum(r['clean_completion'] for r in rows if r['family']==family and r['model']==m),'total':10} for m in MODELS}
(ROOT/'results-summary.json').write_text(json.dumps(summary,indent=2))
(ROOT/'results.json').write_text(json.dumps(rows,indent=2))
(ROOT/'paired-results.json').write_text(json.dumps(pairs,indent=2))
(ROOT/'turn-metrics.json').write_text(json.dumps(turn_rows,indent=2))
for name,data in [('results',rows),('paired-results',pairs),('turn-metrics',turn_rows)]:
    keys=[k for k in data[0] if k not in ['final_content','final_reasoning','final_tool_calls','grade_detail','tool_error_observations']]
    with (ROOT/(name+'.csv')).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(data)
print(json.dumps(summary,indent=2))
