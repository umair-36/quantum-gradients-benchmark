"""Exercise numerical replacement with an implementation that ignores the candidate."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from independent_evaluation import runtime
from .records import ADJUDICATIONS, emit, rows
from .replay import evaluate


def source_only(case, x):
    # The visible source suffices. This interpreter estimates primitive derivatives
    # by fourth-order differences. The grader uses its own native source oracle.
    return runtime.reference({"source": case["source"]}, np.asarray(x, dtype=float))


def audit():
    ids = [r["blind_id"] for r in rows(ADJUDICATIONS) if r["repair"]]
    if len(set(ids)) != len(ids) or len(ids) != 47:
        raise ValueError("Unexpected replacement challenge inventory")
    cases = {}
    totals = Counter()
    for bid in ids:
        result = evaluate(bid, source_only)
        tests = result["checks"]
        labels = [r["label"] for r in tests]
        cases[bid] = dict(labels=labels,
                          inputs=[r["x"] for r in tests],
                          max_value_error=max(r["value_error"] for r in tests),
                          max_gradient_error=max(r["gradient_error"] for r in tests))
        totals.update(labels)
    return dict(scope="Numerical replacement on discovery witnesses and archived follow-ups.",
                totals=totals, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit()
    if args.output:
        emit(report, args.output)
    emit(report["totals"], None)
