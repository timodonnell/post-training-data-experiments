"""Extract exact served evidence and action histories for failures or nonterminating successes."""
import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
TOKENIZER=ROOT/'tokenizer'
tokenizer=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True)
summaries=[]
for path in sorted((ROOT/'evaluation/mochi').glob('*-51*/summary.json')):
    row=json.loads(path.read_text())
    if row.get('reward')==1 and row.get('stop_reason')=='stop':continue
    destination=ROOT/'failure-evidence'/row['id'];destination.mkdir(parents=True,exist_ok=True)
    exchanges=json.loads((path.parent/'http-exchanges.json').read_text())
    last=exchanges[-1]
    response=last['response'];choice=response['choices'][0]
    ids=choice.get('token_ids') or []
    output=tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    prompt=response.get('prompt_text')
    if prompt is None:
        prompt=tokenizer.decode(response['prompt_token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    (destination/'last-input.txt').write_text(prompt)
    (destination/'last-output.txt').write_text(output)
    (destination/'last-input.token-ids.json').write_text(json.dumps(response['prompt_token_ids']))
    (destination/'last-output.token-ids.json').write_text(json.dumps(ids))
    actions=[]
    result=json.loads((path.parent/'result.json').read_text())
    for conversation in result['rollout']['conversations']:
        for i,step in enumerate(conversation['steps']):
            message=step['turn']['message']
            calls=message.get('tool_calls') or []
            actions.append({'turn':i+1,'content':message.get('content'),'reasoning':step['turn'].get('metadata',{}).get('reasoning'),
                            'calls':calls,'observations':step['transition']['observations']})
    (destination/'action-history.json').write_text(json.dumps(actions,indent=2))
    summaries.append({'id':row['id'],'reward':row['reward'],'stop_reason':row['stop_reason'],
                      'last_prompt_tokens':response['usage']['prompt_tokens'],
                      'last_completion_tokens':response['usage']['completion_tokens'],
                      'has_open_thinking_marker':'<|start_think|>' in output,
                      'has_close_thinking_marker':'<|end_think|>' in output,
                      'literal_tool_markup':'<tool_call>' in output,
                      'parsed_final_tool_calls':len(choice['message'].get('tool_calls') or [])})
(ROOT/'failure-evidence/summary.json').write_text(json.dumps(summaries,indent=2))
print(json.dumps(summaries,indent=2))
