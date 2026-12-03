import random
import json
from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task

@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    seed = proposal['seed']
    rng = random.Random(seed)
    kinds = ['alpha', 'beta', 'gamma', 'delta', 'epsilon']
    n_events = rng.randint(30, 60)
    events = []
    for _ in range(n_events):
        kind = rng.choice(kinds)
        value = rng.randint(-100, 100)
        events.append({'kind': kind, 'value': value})
    target_kind = rng.choice(kinds)
    answer_value = sum(e['value'] for e in events if e['kind'] == target_kind)
    answer = str(answer_value)
    # build progress.log with 8000-12000 chars
    log_lines = []
    base_msgs = [
        'INFO: heartbeat ok',
        'DEBUG: cache hit ratio 0.95',
        'INFO: processed batch',
        'WARN: retry scheduled',
        'INFO: connection pool size 10',
        'DEBUG: gc pause 2ms',
        'INFO: task queue depth 3',
        'TRACE: entering function',
        'INFO: metrics flushed',
        'DEBUG: disk usage 42%',
    ]
    total_len = 0
    target_len = rng.randint(8000, 12000)
    while total_len < target_len:
        msg = rng.choice(base_msgs)
        line = f"{msg} #{rng.randint(1, 9999)}\n"
        log_lines.append(line)
        total_len += len(line)
    progress_log = ''.join(log_lines)
    # files dict
    files = {
        'events.jsonl': '\n'.join(json.dumps(e) for e in events) + '\n',
        'query.json': json.dumps({'kind': target_kind}) + '\n',
        'progress.log': progress_log,
    }
    instruction = (
        f"The file /workspace/events.jsonl contains one JSON object per line, each with fields 'kind' (string) and 'value' (integer). "
        f"The file /workspace/query.json contains a JSON object with field 'kind' (string). "
        f"Compute the sum of the 'value' fields for all events whose 'kind' matches the kind in query.json. "
        f"Write the result as a JSON object exactly {{\"answer\": STRING}} to /workspace/output.json, where STRING is the decimal representation of the sum (e.g., 42 or -7). "
        f"The file /workspace/progress.log is optional diagnostic context and is not needed for the calculation. "
        f"All data are local. The concise final artifact is the deliverable; do not include the log or the entire dataset in your answer. "
        f"A short streaming aggregation is sufficient."
    )
    answer_path = 'output.json'
    answer_format = 'json'
    solution = '''
import json
from pathlib import Path

def main():
    base = Path('/workspace')
    with open(base / 'query.json') as f:
        query = json.load(f)
    target = query['kind']
    total = 0
    with open(base / 'events.jsonl') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev['kind'] == target:
                total += ev['value']
    out = {'answer': str(total)}
    with open(base / 'output.json', 'w') as f:
        json.dump(out, f)
    # read back
    with open(base / 'output.json') as f:
        print(f.read())

if __name__ == '__main__':
    main()
'''
    return Case(
        instruction=instruction,
        files=files,
        answer_path=answer_path,
        answer_format=answer_format,
        answer=answer,
        solution=solution,
    )

@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)

PROGRAM = rl_env_build_program(fixtures, sink=task)
