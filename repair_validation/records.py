"""Locate the archived inputs shared by the repair commands."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "production_corpus" / "output"
ADJUDICATIONS = ROOT / "independent_evaluation" / "output" / "adjudications.jsonl"


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def row_by_id(path, field, identifier):
    matches = [r for r in rows(path) if r[field] == identifier]
    if len(matches) != 1:
        raise ValueError(f"Expected one {field}={identifier} in {path.name}, found {len(matches)}")
    return matches[0]


def emit(data, destination):
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if destination is None:
        print(text, end="")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
