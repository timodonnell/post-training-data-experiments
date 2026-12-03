import random
import string
import json
from xml.sax.saxutils import escape

from taskforge.stage30_author.program import rl_env_build_step, rl_env_build_sink, rl_env_build_program
from taskforge.stage40_build_with_program.context import RLEnvBuildContext
from taskcompendium.models import TaskSpec
from support import Case, make_task


@rl_env_build_step
async def fixtures(context: RLEnvBuildContext, proposal: dict) -> Case:
    rng = random.Random(proposal['seed'])

    sample_id = ''.join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(8))
    value = rng.randint(1000, 999999)

    result = {"sample_id": sample_id, "value": value}
    files = {"result.json": json.dumps(result, indent=2) + "\n"}

    answer = f"{sample_id}:{value}"

    instruction = (
        "The analysis is already finished. The file /workspace/result.json "
        "contains a JSON object with keys 'sample_id' (a string) and 'value' (an integer).\n\n"
        "Read that file and persist the required answer to "
        "/workspace/output/answer.xml. The answer is the concatenation of the sample_id, "
        "a colon ':', and the value, i.e. sample_id + ':' + str(value).\n\n"
        "Write an XML file with a single root element <answer> whose text content is that "
        "answer string. The element must have no attributes and no child elements. "
        "Use proper XML escaping for the text.\n\n"
        "The output directory may not exist yet; create it if needed. "
        "Do not just state the answer in chat: the file /workspace/output/answer.xml must "
        "exist and contain the correct value.\n"
    )

    solution = (
        "import json\n"
        "import os\n"
        "from xml.sax.saxutils import escape\n"
        "\n"
        "with open('/workspace/result.json') as f:\n"
        "    data = json.load(f)\n"
        "answer = str(data['sample_id']) + ':' + str(data['value'])\n"
        "os.makedirs('/workspace/output', exist_ok=True)\n"
        "with open('/workspace/output/answer.xml', 'w') as f:\n"
        "    f.write('<answer>' + escape(answer) + '</answer>')\n"
        "with open('/workspace/output/answer.xml') as f:\n"
        "    content = f.read()\n"
        "print(content)\n"
    )

    return Case(
        instruction=instruction,
        files=files,
        answer_path="output/answer.xml",
        answer_format="xml",
        answer=answer,
        solution=solution,
    )


@rl_env_build_sink
async def task(context: RLEnvBuildContext, fixtures: Case, proposal: dict) -> TaskSpec:
    return make_task(context, proposal, fixtures)


PROGRAM = rl_env_build_program(fixtures, sink=task)
