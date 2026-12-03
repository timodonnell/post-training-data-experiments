import random
import json
from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task

@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    rng = random.Random(proposal['seed'])
    cohorts = ['alpha', 'beta', 'gamma', 'delta']
    target = rng.choice(cohorts)
    other_cohorts = [c for c in cohorts if c != target]
    samples = []
    n = rng.randint(6, 12)
    for i in range(n):
        sample = f"S{rng.randint(100, 999)}"
        if rng.random() < 0.4:
            cohort = target
        else:
            cohort = rng.choice(other_cohorts)
        value = rng.randint(-50, 150)
        include = 'yes' if rng.random() < 0.7 else 'no'
        samples.append((sample, cohort, value, include))
    # Ensure at least two selected rows for target cohort with include yes
    selected = [s for s in samples if s[1] == target and s[3] == 'yes']
    while len(selected) < 2:
        sample = f"S{rng.randint(100, 999)}"
        value = rng.randint(-50, 150)
        samples.append((sample, target, value, 'yes'))
        selected.append((sample, target, value, 'yes'))
    # Ensure at least one row with other cohort and include yes (to test filtering)
    if not any(s[1] != target and s[3] == 'yes' for s in samples):
        sample = f"S{rng.randint(100, 999)}"
        value = rng.randint(-50, 150)
        other = rng.choice(other_cohorts)
        samples.append((sample, other, value, 'yes'))
    # Ensure at least one row with target cohort and include no
    if not any(s[1] == target and s[3] == 'no' for s in samples):
        sample = f"S{rng.randint(100, 999)}"
        value = rng.randint(-50, 150)
        samples.append((sample, target, value, 'no'))
    # Shuffle for variety
    rng.shuffle(samples)
    csv_lines = ['sample,cohort,value,include']
    for s in samples:
        csv_lines.append(f"{s[0]},{s[1]},{s[2]},{s[3]}")
    csv_text = '\n'.join(csv_lines) + '\n'
    query = {'cohort': target}
    query_text = json.dumps(query)
    # Compute expected answer
    total = sum(int(s[2]) for s in samples if s[1] == target and s[3] == 'yes')
    answer = str(total)
    # Reference solution
    solution = '''import json
import csv
from pathlib import Path

base = Path('/workspace')
with open(base / 'query.json') as f:
    query = json.load(f)
target = query['cohort']
total = 0
with open(base / 'measurements.csv', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['cohort'] == target and row['include'] == 'yes':
            total += int(row['value'])
with open(base / 'answer.json', 'w') as f:
    json.dump({'answer': str(total)}, f)
'''
    instruction = (
        "You are given two files in /workspace: measurements.csv and query.json. "
        "measurements.csv has columns sample,cohort,value,include. query.json contains a JSON object with a 'cohort' field. "
        "Compute the integer SUM of 'value' for all rows where 'cohort' equals the requested cohort AND 'include' is 'yes'. "
        "Ignore rows with other cohorts or include != 'yes'. Values may be negative. "
        "Write the result as a JSON object exactly like {\"answer\": \"<sum>\"} to /workspace/answer.json. "
        "The answer must be a string containing the integer sum (e.g., \"42\"). "
        "Do not output the mean; only the sum. "
        "Ensure the output file is created at the specified path."
    )
    files = {
        'measurements.csv': csv_text,
        'query.json': query_text,
    }
    return Case(
        instruction=instruction,
        files=files,
        answer_path='answer.json',
        answer_format='json',
        answer=answer,
        solution=solution,
    )

@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)

PROGRAM = rl_env_build_program(fixtures, sink=task)
