import random
import json
from xml.sax.saxutils import escape

from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task


@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    seed = proposal['seed']
    rng = random.Random(seed)

    dirs = ['data sets', "o'brien dir", 'quoted "zone"', 'mixed \' and " set']
    subdir = rng.choice(dirs)
    fname = rng.choice(['records.csv', 'sample table.csv', 'values "v2".csv', "items'list.csv"])
    csv_rel = subdir + '/' + fname
    query_path = 'query.json'

    n = rng.randint(3, 6)
    ids = []
    used = set()
    while len(ids) < n:
        sid = 'S' + str(rng.randint(1000, 9999))
        if sid not in used:
            used.add(sid)
            ids.append(sid)
    ids.sort()
    selected = rng.choice(ids)

    specials = [
        "It's a \"quote\" & <tag> done",
        "She said \"hi\" & left <now>",
        "Ampersand & apostrophe ' and \"quotes\"",
        "Angle <b> & \"q\" it's",
    ]
    base = rng.choice(specials)
    lines = [base, 'second line', rng.choice(specials)]
    selected_text = '\n'.join(lines)

    rows = []
    for sid in ids:
        if sid == selected:
            text = selected_text
        else:
            text = rng.choice(specials) + ' ' + str(rng.randint(1, 99))
        rows.append((sid, text))

    def csv_quote(field: str) -> str:
        return '"' + field.replace('"', '""') + '"'

    csv_lines = ['sample,text']
    for sid, text in rows:
        csv_lines.append(csv_quote(sid) + ',' + csv_quote(text))
    csv_text = '\n'.join(csv_lines) + '\n'

    query = {'input_path': csv_rel, 'sample': selected}
    query_text = json.dumps(query, indent=2) + '\n'

    answer_path = rng.choice(['answer.xml', 'out/result.xml', 'outputs/final answer.xml'])
    answer_xml = '<answer>' + escape(selected_text) + '</answer>'

    instruction = (
        'Read /workspace/' + query_path + '. It is a JSON object with keys "input_path" '
        '(a path relative to /workspace) and "sample" (a sample identifier).\n'
        'Read the CSV file at /workspace/<input_path>. It has a header row with columns '
        'sample,text. Fields may be quoted with double quotes and may contain commas, '
        'double quotes (escaped by doubling), apostrophes, ampersands, angle brackets, '
        'and embedded newlines.\n'
        'Find the row whose sample column exactly equals the "sample" value from the JSON, '
        'and take its text column value exactly as parsed.\n'
        'Write to /workspace/' + answer_path + ' an XML document consisting of exactly one '
        '<answer> element containing the selected text, with XML special characters '
        '(&, <, >) properly escaped. Do not add attributes, children, or extra whitespace.\n'
        'The output format is XML. The answer is a string. Create any needed parent '
        'directories. The task is complete only when the file is written; chat-only '
        'answers do not count.'
    )

    solution = (
        'import csv\n'
        'import json\n'
        'import os\n'
        'from xml.sax.saxutils import escape\n'
        '\n'
        'with open("/workspace/query.json", "r", encoding="utf-8") as f:\n'
        '    q = json.load(f)\n'
        'rel = q["input_path"]\n'
        'target = q["sample"]\n'
        'path = os.path.join("/workspace", rel)\n'
        'text = None\n'
        'with open(path, "r", encoding="utf-8", newline="") as f:\n'
        '    reader = csv.DictReader(f)\n'
        '    for row in reader:\n'
        '        if row["sample"] == target:\n'
        '            text = row["text"]\n'
        '            break\n'
        'if text is None:\n'
        '    raise SystemExit("sample not found")\n'
        'out = "/workspace/' + answer_path + '"\n'
        'parent = os.path.dirname(out)\n'
        'if parent:\n'
        '    os.makedirs(parent, exist_ok=True)\n'
        'with open(out, "w", encoding="utf-8") as f:\n'
        '    f.write("<answer>" + escape(text) + "</answer>")\n'
        'with open(out, "r", encoding="utf-8") as f:\n'
        '    data = f.read()\n'
        'assert data.startswith("<answer>") and data.endswith("</answer>")\n'
    )

    files = {
        query_path: query_text,
        csv_rel: csv_text,
    }

    return Case(
        instruction=instruction,
        files=files,
        answer_path=answer_path,
        answer_format='xml',
        answer=selected_text,
        solution=solution,
    )


@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)


PROGRAM = rl_env_build_program(fixtures, sink=task)
