"""Run one submitted patch set without giving any feedback to its author."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import copy
import hashlib
import importlib
import json
import sys
import warnings

import numpy as np
import pennylane as qml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from repair_validation.replay import score_result


@contextmanager
def trace_qnodes():
    """Record the coordinates, pending tape transforms and operators used in a real call."""
    records = []
    original = qml.QNode.__call__

    def observed(node, *args, **kwargs):
        result = original(node, *args, **kwargs)
        if len(records) < 2:
            try:
                coords = np.asarray(args[0], dtype=float).reshape(-1).tolist()
                tape = qml.workflow.construct_tape(node, level=0)(*args, **kwargs)
                records.append({"coordinates": coords, "transforms": [str(t) for t in node.compile_pipeline],
                                "diff_method": str(node.diff_method), "max_diff": node.execute_kwargs.get("max_diff"),
                                "operations": [op.name for op in tape.operations]})
            except (ValueError, TypeError, AttributeError, IndexError):
                pass
        return result

    qml.QNode.__call__ = observed
    try:
        yield records
    finally:
        qml.QNode.__call__ = original


def grade(name, output):
    personal = HERE / "submissions" / name
    sys.path[:0] = [str(personal), str(HERE / "common")]
    solution = importlib.import_module("solution")
    arm = "basic" if name in ("P", "R") else "extended"
    data = (HERE / "packets" / (arm + ".jsonl")).read_bytes()
    packet = {r["id"]: r for r in map(json.loads, data.splitlines())}
    challenges = json.loads((HERE / "output/challenges.json").read_text(encoding="utf8"))
    results = []
    for row in challenges:
        case = packet[row["id"]]
        try:
            site, reason = solution.decide(copy.deepcopy(case))
            assert isinstance(site, str) and isinstance(reason, str)
        except Exception as exc:
            site, reason = "decision_error", repr(exc)
        checks, trace = [], []
        edited = site not in ("unchanged", "abstain", "decision_error")
        for j, p in enumerate(row["points"]):
            label, error = p["original"], None
            if edited:
                try:
                    x = tuple(p["x"])
                    if j == 1:
                        with trace_qnodes() as trace:
                            result = solution.run(copy.deepcopy(case), x)
                    else:
                        result = solution.run(copy.deepcopy(case), x)
                    score = score_result(result, (p["value"], np.array(p["gradient"])), len(x),
                                         case["execution"]["tolerances"])
                    label = score["label"]
                except Exception as exc:
                    label, error = "callback_error", repr(exc)
            checks.append({"kind": p["kind"], "label": label, **({"error": error} if error else {})})
        passed = all(q["label"] == "agreement" for q in checks)
        results.append({"id": row["id"], "affected": row["affected"], "mechanism": row["mechanism"],
                        "site": site, "reason": reason, "site_matches": site in row["sites"],
                        "edited": edited, "all_points_pass": passed,
                        "repair_success": row["affected"] and edited and passed, "checks": checks, "trace": trace})
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(personal.glob("*.py"))}
    report = {"participant": name, "packet_sha256": hashlib.sha256(data).hexdigest(), "submitted_files": hashes,
              "results": results}
    output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8")
    print(name, "passing repairs", sum(r["repair_success"] for r in results), "control edits",
          sum(r["edited"] and not r["affected"] for r in results))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("participant", choices=["P","Q","R","S"])
    args = parser.parse_args()
    grade(args.participant, HERE / ("output/" + args.participant + ".json"))
