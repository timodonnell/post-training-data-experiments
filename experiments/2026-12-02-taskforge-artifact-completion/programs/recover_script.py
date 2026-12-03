import random
import csv
import io
from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task


def _prop(r):
    return (r[1] - r[2]) / r[1]


def _abs(r):
    return r[1] - r[2]


def _pick_prop(rows):
    return max(rows, key=lambda r: (_prop(r), [-ord(c) for c in r[0]]))


def _pick_abs(rows):
    return max(rows, key=lambda r: (_abs(r), [-ord(c) for c in r[0]]))


@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    seed = proposal['seed']
    rng = random.Random(seed)
    n = rng.randint(5, 9)
    samples = set()
    while len(samples) < n:
        samples.add(''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=rng.randint(3, 6))))
    samples = sorted(samples)

    # Build rows with a guaranteed large-before row that has big absolute reduction
    # but modest proportional reduction.
    big_sample = samples[0]
    big_before = rng.randint(5000, 9000)
    big_after = big_before - rng.randint(1500, 2500)  # big absolute drop
    rows = [(big_sample, big_before, big_after)]

    for s in samples[1:]:
        before = rng.randint(10, 900)
        after = rng.randint(0, before - 1)
        rows.append((s, before, after))

    # Force a distinct proportional winner among the small rows with high ratio.
    prop_candidates = [r for r in rows if r[0] != big_sample]
    # Give one small row a very high proportional reduction.
    winner_idx = rng.randrange(len(prop_candidates))
    w = prop_candidates[winner_idx]
    # before small, after tiny -> ratio close to 1
    w_before = rng.randint(50, 200)
    w_after = rng.randint(0, max(0, w_before // 50))
    new_winner = (w[0], w_before, w_after)
    for i, r in enumerate(rows):
        if r[0] == new_winner[0]:
            rows[i] = new_winner
            break

    # Ensure all other small rows have strictly lower proportional reduction than winner.
    win_ratio = _prop(new_winner)
    for i, r in enumerate(rows):
        if r[0] in (big_sample, new_winner[0]):
            continue
        s, b, a = r
        # cap ratio below win_ratio
        max_after = int(b * (1.0 - win_ratio)) - 1
        if max_after < 0:
            max_after = 0
        if a > max_after:
            a = rng.randint(0, max(0, max_after))
        rows[i] = (s, b, a)

    # Ensure big_sample's absolute reduction exceeds every other row's absolute reduction.
    big_abs = _abs(rows[0])
    for i, r in enumerate(rows):
        if r[0] == big_sample:
            continue
        s, b, a = r
        if _abs(r) >= big_abs:
            # shrink before so absolute reduction is smaller
            new_b = big_abs + a + rng.randint(1, 50)
            # but keep proportional reduction below win_ratio
            max_after = int(new_b * (1.0 - win_ratio)) - 1
            if max_after < 0:
                max_after = 0
            new_a = min(a, max_after)
            if new_b <= new_a:
                new_b = new_a + 1
            rows[i] = (s, new_b, new_a)

    # Recheck and repair if needed.
    for _ in range(20):
        prop_win = _pick_prop(rows)
        abs_win = _pick_abs(rows)
        if prop_win[0] != abs_win[0] and prop_win[0] == new_winner[0]:
            break
        # If prop winner isn't the intended one, boost it.
        if prop_win[0] != new_winner[0]:
            for i, r in enumerate(rows):
                if r[0] == new_winner[0]:
                    s, b, a = r
                    new_b = max(2, b)
                    new_a = 0
                    rows[i] = (s, new_b, new_a)
                    break
        # If abs winner equals prop winner, push big_sample's abs reduction up.
        if _pick_abs(rows)[0] == _pick_prop(rows)[0]:
            for i, r in enumerate(rows):
                if r[0] == big_sample:
                    s, b, a = r
                    new_b = b + rng.randint(500, 2000)
                    rows[i] = (s, new_b, a)
                    break

    prop_win = _pick_prop(rows)
    abs_win = _pick_abs(rows)
    if prop_win[0] == abs_win[0]:
        # Last resort: add a new row with huge absolute reduction.
        extra = 'zz' + ''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=3))
        while extra in [r[0] for r in rows]:
            extra = 'zz' + ''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=3))
        huge_b = 20000
        huge_a = 0
        rows.append((extra, huge_b, huge_a))
        # But huge_a=0 gives ratio 1.0, so make it not max proportional.
        # Instead use a large before with moderate after.
        rows[-1] = (extra, huge_b, huge_b // 2)
        prop_win = _pick_prop(rows)
        abs_win = _pick_abs(rows)
        if prop_win[0] == abs_win[0]:
            # Force prop winner to be a different row with ratio 1.0
            for i, r in enumerate(rows):
                if r[0] != abs_win[0]:
                    s, b, a = r
                    rows[i] = (s, max(b, 2), 0)
                    break

    answer = _pick_prop(rows)[0]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(['sample', 'before', 'after'])
    for r in rows:
        writer.writerow(r)
    csv_text = buf.getvalue()

    starter = '''import csv

with open('/workspace/measurements.csv') as f:
    reader = csv.reader(f, delimiter=' ')
    rows = list(reader)

best = None
best_ratio = -1.0
for row in rows[1:]:
    sample = row[0]
    before = int(row[1])
    after = int(row[2])
    ratio = (before - after) / before
    if ratio > best_ratio:
        best_ratio = ratio
        best = sample

with open('/workspace/answer.xml', 'w') as f:
    f.write('<answer>' + best + '</answer>')
'''

    files = {
        'measurements.csv': csv_text,
        'analyze.py': starter,
    }

    instruction = (
        "The file /workspace/measurements.csv contains columns sample,before,after with positive integer before "
        "and 0 <= after < before. Compute the sample with the largest proportional reduction "
        "(before-after)/before. Break ties by lexicographically smallest sample. "
        "Write the answer as XML to /workspace/answer.xml: exactly one <answer> element containing the sample name "
        "as escaped text, no attributes or children. "
        "A broken starter script /workspace/analyze.py is provided; it uses the wrong CSV delimiter and will fail. "
        "You may repair or replace it. The task is to compute and persist the answer, not to obey one implementation. "
        "Do not answer in chat; submit the file."
    )

    return Case(
        instruction=instruction,
        files=files,
        answer_path='answer.xml',
        answer_format='xml',
        answer=answer,
        solution=(
            "import csv\n"
            "from xml.sax.saxutils import escape\n"
            "\n"
            "rows = []\n"
            "with open('/workspace/measurements.csv', newline='') as f:\n"
            "    reader = csv.DictReader(f)\n"
            "    for row in reader:\n"
            "        rows.append((row['sample'], int(row['before']), int(row['after'])))\n"
            "\n"
            "def prop(r):\n"
            "    return (r[1] - r[2]) / r[1]\n"
            "\n"
            "best = max(rows, key=lambda r: (prop(r), [-ord(c) for c in r[0]]))\n"
            "answer = best[0]\n"
            "\n"
            "with open('/workspace/answer.xml', 'w') as f:\n"
            "    f.write('<answer>' + escape(answer) + '</answer>')\n"
            "\n"
            "with open('/workspace/answer.xml') as f:\n"
            "    print(f.read())\n"
        ),
    )


@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)


PROGRAM = rl_env_build_program(fixtures, sink=task)
