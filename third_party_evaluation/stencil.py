"""Post hoc comparison on 166 visible cases with three serial paired repetitions.

Gradcheck runs unmodified. Record the actual double-precision forward calls it
makes. Compare the center and each coordinate neighbor to source *values*.
Also reuse those source values for a two-point source gradient as a diagnostic.
Compare to the original source checker on the same blind candidate interpreters.
Times are local wall-clock measurements, excluding setup and probe generation.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter
from statistics import median

import numpy as np

from independent_evaluation import checker, probes, runtime
from . import callbacks, run, score

REPEATS = 3


class Recorded(run.Counted):
    def __init__(self, api):
        super().__init__(api)
        self.seen = {}

    def value(self, x):
        v = super().value(x)
        self.seen[tuple(x)] = v
        return v


def scalar(row, x):
    if isinstance(row["source"]["gates"][0], str):
        return runtime._public_reference(row["source"], x)[0]
    return checker.source_value(row, x)


def different(ref, candidate, tol):
    diff = np.abs(np.asarray(ref) - candidate)
    if not np.all(np.isfinite(diff)):
        raise ArithmeticError("Nonfinite comparison")
    return bool(np.any(diff > tol["gradient_atol"] + tol["gradient_rtol"] * np.abs(ref)))


def evaluate(row, api, x, reverse, counts, times):
    h = run.SETTINGS["eps"]
    tol = row["execution"]["tolerances"]
    atol = tol["value_atol"]
    assert h == 1e-6 and atol == 1e-10
    module = checker if checker.supports(row) else runtime

    def combined():
        start = perf_counter()
        recorded = Recorded(api)
        result = run.native_check(recorded, x)
        if result["status"] not in ("pass", "flag"):
            raise RuntimeError(result)
        center_error = abs(recorded.seen[tuple(x)] - scalar(row, x))
        baseline = result["status"] == "flag" or center_error > atol
        end = perf_counter()
        # Reuse the candidate samples, including the central point.
        source_shifts = []
        errors = []
        for d in np.eye(len(x)) * h:
            left, right = x - d, x + d
            pair = (scalar(row, left), scalar(row, right))
            source_shifts.append(pair)
            errors.extend(abs(v - recorded.seen[tuple(y)]) for v, y in zip(pair, (left, right)))
        if not all(map(math.isfinite, [center_error, *errors])):
            raise ArithmeticError("Nonfinite value")
        shifted = max(errors) > atol
        enhanced = baseline or shifted
        times["combined"] += end - start
        times["extra_stencil"] += perf_counter() - end
        counts["combined_candidate_forward_callbacks"] += recorded.forward_calls
        counts["combined_candidate_gradient_callbacks"] += recorded.backward_calls
        counts["combined_center_source_values"] += 1
        counts["extra_source_values"] += len(errors)
        return baseline, enhanced, shifted, max(errors), result["status"], source_shifts

    def source_check():
        start = perf_counter()
        fv, fg = module.reference(row, x)
        cv, cg = module.candidate(row, x)
        if not np.isfinite([fv, cv]).all():
            raise ArithmeticError("Nonfinite value")
        grad_flag = different(fg, cg, tol)
        source_flag = abs(cv - fv) > atol or grad_flag
        times["source_checker"] += perf_counter() - start
        counts["source_checker_joint_candidate_calls"] += 1
        if isinstance(row["source"]["gates"][0], str):
            counts["source_checker_analytic_value_gradient_calls"] += 1
        else:
            counts["source_checker_primitive_source_values"] += 1 + 4 * len(x)
        return grad_flag, source_flag, cg

    if reverse:
        g, ref, cg = source_check()
        old, new, near, worst, status, pairs = combined()
    else:
        old, new, near, worst, status, pairs = combined()
        g, ref, cg = source_check()
    central = np.array([(b - a) / (2 * h) for a, b in pairs])
    return dict(combined=old, extended=new, source_checker=ref,
                source_gradient=g, neighbor_value=near, torch=status,
                two_point_source_gradient=different(central, cg, tol),
                max_neighbor_value_gap=worst)


def timed_rows(rows):
    totals = [Counter() for _ in range(REPEATS)]
    tests = []
    excluded = 0
    h = run.SETTINGS["eps"]
    for i, row in enumerate(rows, 1):
        api = callbacks.adapt(row)
        warmed = False
        for slot, point in enumerate(probes.points(row, salt="discovery", count=20), 1):
            x = np.asarray(point, dtype=np.float64)
            if np.any(x - h < api.bounds[:, 0]) or np.any(x + h > api.bounds[:, 1]):
                excluded += 1
                continue
            if not warmed:
                evaluate(row, api, x, False, Counter(), Counter())
                warmed = True
            timings = []
            for rep in range(REPEATS):
                reverse = (len(tests) + rep) % 2 == 1
                counts, times = Counter(), Counter()
                decision = evaluate(row, api, x, reverse, counts, times)
                if rep == 0:
                    first, calls = decision, counts
                elif decision != first or counts != calls:
                    raise RuntimeError(f"Unstable decisions or counts: {row['id']} at {slot}")
                times["extended"] = times["combined"] + times["extra_stencil"]
                totals[rep].update(times)
                timings.append(dict(source_checker_first=reverse, seconds=times))
            tests.append(dict(id=row["id"], slot=slot, x=x.tolist(), counts=calls,
                              timings=timings, **first))
        if not warmed:
            raise RuntimeError("Missing eligible probes")
        if i % 10 == 0:
            print(f"{i}/{len(rows)} cases done, {len(tests)} inputs", file=sys.stderr, flush=True)
    return tests, excluded, totals


def verify(tests, excluded, cases):
    saved = score.index(score.rows(score.OUT / "blind_predictions.jsonl"), "id")
    prior = score.index(score.rows(score.PRIOR / "predictions.jsonl"), "id")
    if len(tests) != 2978 or cases != 166 or excluded != 342:
        raise RuntimeError("Unexpected case or input counts")
    counts = Counter(excluded=excluded)
    for t in tests:
        idx = t["slot"] - 1
        p = saved[t["id"]]["points"][idx]
        q = prior[t["id"]]["probes"][idx]
        score.require(t["x"] == p["x"] == q["x"] and t["torch"] == p["status"],
                      "Probe or gradcheck decision changed")
        forward = q["value_error_ratio"] > 1
        grad = q["source_gradient_error_ratio"] > 1
        score.require(t["combined"] == (forward or p["status"] == "flag")
                      and t["source_gradient"] == grad and t["source_checker"] == (forward or grad),
                      "Center comparison changed")
        counts.update(t["counts"])
    for kind in ("forward", "backward"):
        callback = "gradient" if kind == "backward" else "forward"
        score.require(counts[f"combined_candidate_{callback}_callbacks"] ==
                      sum(r[f"{kind}_calls"] for r in saved.values()), "Callback count changed")
    return counts


def summarize(tests):
    linked = score.archived_labels()
    affected = {k for k, v in linked.items() if v[0]["verdict"] == "verified_mismatch"}
    score.require(len(affected) == 47, "Unexpected labels")

    def summary(name):
        chosen = [t for t in tests if t[name]]
        ids = {t["id"] for t in chosen}
        return dict(flagged=len(chosen), flagged_among_gradient_errors=sum(t["source_gradient"] for t in chosen),
                    other_flags=sum(not t["source_gradient"] for t in chosen),
                    affected_cases=len(ids & affected), controls=len(ids - affected))

    return {k:summary(k) for k in ("combined", "extended", "source_checker",
                                   "source_gradient", "neighbor_value", "two_point_source_gradient")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=score.OUT / "stencil.json")
    parser.add_argument("--details", type=Path, default=score.OUT / "stencil_points.jsonl")
    args = parser.parse_args()
    torch = run.torch_api()[0]
    run.fixtures()
    rows = score.rows(run.BLIND)
    tests, excluded, totals = timed_rows(rows)
    counts = verify(tests, excluded, len(rows))
    methods = summarize(tests)
    result = dict(scope="Post hoc. Blind interpreters. One warm-up at the first eligible input per case. "
                        "Three serial paired repetitions per input with alternating order. "
                        "Each repetition total sums the time at all eligible inputs. "
                        "Counts are per repetition. Timings exclude setup, probe choice, warm-up, "
                        "grading and the two-point diagnostic. Callbacks are software calls.",
                  python=platform.python_version(), torch=str(torch.__version__), step=run.SETTINGS["eps"],
                  device="cpu", torch_threads=torch.get_num_threads(), platform=platform.system(),
                  repetitions=REPEATS, eligible=len(tests), cases=len(rows), counts=counts,
                  seconds_by_repetition=totals, seconds={k:median(t[k] for t in totals) for k in totals[0]},
                  methods=methods, new_flags=[{k:t[k] for k in ("id", "slot", "x", "max_neighbor_value_gap")}
                                             for t in tests if t["extended"] and not t["combined"]])
    run.write(args.details, tests, lines=True)
    run.write(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
