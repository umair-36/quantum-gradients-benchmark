"""Score any local repair callable on one previously adjudicated blind case."""

import argparse
from collections import Counter
from copy import deepcopy
import importlib
from pathlib import Path
import sys

import numpy as np

from .records import ADJUDICATIONS, RELEASE, ROOT, emit, row_by_id, rows

sys.path.insert(0, str(ROOT / "quantum_gradient_corpus" / "src"))
from independent_evaluation import authority
from independent_evaluation.grade import numerical


def score_result(result, reference, size, tolerances):
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        return {"label": "malformed_result", "reason": "Expected (scalar, gradient vector)"}
    try:
        value, gradient = map(np.asarray, result)
        if value.shape != () or gradient.shape != (size,):
            return {"label": "malformed_result", "reason": f"Expected scalar and vector of length {size}"}
        if value.dtype.kind not in "iuf" or gradient.dtype.kind not in "iuf":
            return {"label": "malformed_result", "reason": "Expected real numerical values"}
        value = float(value)
        gradient = gradient.astype(float)
    except Exception as exc:
        return {"label": "malformed_result", "reason": type(exc).__name__}
    if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
        return {"label": "nonfinite_result"}
    return numerical(reference, (value, gradient), tolerances)


def challenge(blind_id):
    case = row_by_id(RELEASE / "blind" / "cases.jsonl", "id", blind_id)
    matched = [r for r in rows(ADJUDICATIONS) if r["blind_id"] == blind_id and r["repair"]]
    if len(matched) != 1:
        raise ValueError(f"Expected one primary repair challenge for {blind_id}, found {len(matched)}")
    row = matched[0]
    pair = row_by_id(RELEASE / "cases.jsonl", "pair_id", row["pair_id"])
    if pair["source_contract"] != case["source"] or pair["blind_candidate"] != case["candidate"]:
        raise ValueError("Case and source-pipeline record disagree")
    points = [(p["kind"], tuple(p["x"])) for p in row["repair"]["checks"]]
    if points[0][0] != "predicted_witness" or Counter(k for k, _ in points) != {
        "predicted_witness": 1, "interior": 8, "near_witness": 2, "rule_probe": 6
    } or len({x for _, x in points}) != 17:
        raise ValueError("Malformed primary challenge")
    return case, pair, points


def evaluate(blind_id, solver):
    """Call solver(visible_case, coordinate_tuple) once per point and recompute the source oracle."""
    case, pair, points = challenge(blind_id)
    n = len(case["source"]["parameters"])
    checks = []
    for kind, x in points:
        reference = authority.truth(pair, x)
        if not (np.isfinite(reference[0]) and np.asarray(reference[1]).shape == (n,)
                and np.all(np.isfinite(reference[1]))):
            raise ValueError("Invalid source oracle")
        try:
            result = solver(deepcopy(case), x)
        except Exception as exc:
            scored = {"label": "callback_error", "reason": type(exc).__name__}
        else:
            scored = score_result(result, reference, n, case["execution"]["tolerances"])
        checks.append({"kind": kind, "x": list(x), **scored})
    return {
        "blind_id": blind_id, "pair_id": pair["pair_id"],
        "witness_label": checks[0]["label"],
        "fresh_counts": dict(Counter(check["label"] for check in checks[1:])),
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Blind ID of a case with a primary repair challenge")
    parser.add_argument("--solver", required=True, help="Importable local module:function")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    module, name = args.solver.split(":", 1)
    solver = getattr(importlib.import_module(module), name)
    if not callable(solver):
        parser.error("The solver must be callable")
    report = evaluate(args.case, solver)
    emit(report, args.output)
    return 0 if all(check["label"] == "agreement" for check in report["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
