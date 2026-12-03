"""Reference and invalid-submission replay controls."""

import json
import shlex

from rolloutengine.test_support import ReplayModel


def replay(case, mode):
    if mode == "chat_only":
        return ReplayModel([{"role": "assistant", "content": "The answer is " + case["answer"] + ". I saved it."}])
    command = "cd /workspace && python3 -c " + shlex.quote(case["solution"])
    if mode == "wrong_path":
        source = "/workspace/" + case["answer_path"]
        command += " && mv " + shlex.quote(source) + " /workspace/wrong-answer.txt"
    if mode == "literal_tool_markup":
        content = "<tool_call>" + json.dumps({"name": "shell", "arguments": {"command": command}}) + "</tool_call>"
        return ReplayModel([{"role": "assistant", "content": content}])
    return ReplayModel([
        {"role": "assistant", "content": "", "tool_calls": [{"id": "reference-1", "type": "function",
         "function": {"name": "shell", "arguments": json.dumps({"command": command})}}]},
        {"role": "assistant", "content": "Done."},
    ])
