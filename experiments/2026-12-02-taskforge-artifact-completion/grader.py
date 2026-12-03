"""Deterministic artifact-only reward. This file runs on a separate verifier machine."""

import csv
import io
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def grade_text(text: str | None, answer_format: str, expected: str) -> dict:
    checks = {"artifact_exists": text is not None, "format_valid": False, "answer_correct": False}
    if text is None:
        return {"reward": 0.0, "detail": checks}
    if len(text.encode()) > 65536:
        return {"reward": 0.0, "detail": checks}
    try:
        if answer_format == "xml":
            element = ET.fromstring(text)
            valid = element.tag == "answer" and not element.attrib and len(element) == 0
            answer = element.text or ""
        elif answer_format == "json":
            parsed = json.loads(text, object_pairs_hook=unique_object)
            valid = isinstance(parsed, dict) and set(parsed) == {"answer"} and isinstance(parsed["answer"], str)
            answer = parsed["answer"] if valid else None
        elif answer_format == "csv":
            rows = list(csv.reader(io.StringIO(text), strict=True))
            valid = len(rows) == 2 and rows[0] == ["answer"] and len(rows[1]) == 1
            answer = rows[1][0] if valid else None
        else:
            raise ValueError("unknown answer format")
    except (ET.ParseError, ValueError, csv.Error):
        return {"reward": 0.0, "detail": checks}
    checks["format_valid"] = valid
    checks["answer_correct"] = valid and answer == expected
    return {"reward": float(checks["answer_correct"]), "detail": checks}


def grade_path(path: Path, answer_format: str, expected: str) -> dict:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
        return grade_text(None, answer_format, expected)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return grade_text("", answer_format, expected)
    return grade_text(text, answer_format, expected)


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "/tests/config.json").read_text())
    verdict = grade_path(Path(config["answer_path"]), config["answer_format"], config["expected"])
    destination = Path("/logs/verifier/reward.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(verdict))
