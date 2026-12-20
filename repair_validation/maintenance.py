"""Evaluate fixed gradient conversion matrices on all explicitly mapped cases."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .records import ADJUDICATIONS, RELEASE, emit, rows
from independent_evaluation import authority, checker, grade, probes
from production_corpus import pipelines
from qgc import engine
from qgc.data import packed
from third_party_evaluation import score


def eligible(row):
    c = row["candidate"]
    return isinstance(c, dict) and (c.get("coordinates") is not None
                                   or "coordinate_stages_in_application_order" in c)


def original_matrix(row):
    c = row["candidate"]
    if "coordinate_stages_in_application_order" in c:
        return np.array(c["returned_gradient_left_multiplier"], dtype=float)
    # The historical configuration stores the matrix *before* transposition.
    return np.array(c["gradient"]["matrix"], dtype=float).T


def unique_fields(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def decode(edit, original):
    """Read a data-only edit. Never import code from a submission."""
    if edit == "unchanged":
        return original.copy()
    if type(edit) is not dict or set(edit) != {"matrix"}:
        raise ValueError('Expected "unchanged" or an object with just the field "matrix"')
    raw, d = edit["matrix"], len(original)
    if (type(raw) is not list or len(raw) != d
            or any(type(line) is not list or len(line) != d for line in raw)
            or any(type(v) not in (int, float) for line in raw for v in line)):
        raise ValueError(f"Expected a {d} by {d} matrix of real numbers")
    try:
        matrix = np.asarray(raw, dtype=float)
    except OverflowError as exc:
        raise ValueError("Matrix entries must fit in double precision") from exc
    if not np.isfinite(matrix).all():
        raise ValueError("Matrix entries must be finite")
    return matrix


def read_submission(path, cases):
    edits = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
    if not isinstance(edits, dict) or set(edits) != set(cases):
        raise ValueError("Supply exactly one edit for every eligible case ID")
    for bid, edit in edits.items():
        try:
            decode(edit, original_matrix(cases[bid]))
        except ValueError as exc:
            raise ValueError(f"{bid}: {exc}") from exc
    return edits


def internal(pair, x):
    """Run the native pipeline up to the last gradient conversion."""
    source, cfg = pair["source_contract"], pair["candidate_config"]
    names = source["parameters"]
    point = dict(zip(names, map(float, x), strict=True))
    engine.validate_assignment(point, source)
    if pair["study"] == "program_production":
        lowered, total, bias, _ = pipelines.compile_case(packed(source), packed(cfg))
        y = total @ x + bias
        config = engine.candidate_config(cfg["transforms"])
        v, u = engine.candidate_result(lowered, config, dict(zip(names, y, strict=True)))
    elif pair["study"] == "original":
        # Single-threaded. Substitute I only at the final conversion to expose
        # the internal gradient without changing the map, gates or passes.
        with patch.object(engine, "_pullback", lambda matrix, fault: np.eye(len(matrix))):
            v, u = engine.candidate_result(source, cfg, point)
    else:
        raise ValueError("Unsupported coordinate pipeline")
    return v, np.asarray(u)


@dataclass
class Observation:
    x: np.ndarray
    value: float
    internal_gradient: np.ndarray
    reference: tuple
    tolerances: dict

    def passes(self, matrix):
        with np.errstate(over="ignore", invalid="ignore"):
            gradient = matrix @ self.internal_gradient
        if not np.isfinite(gradient).all():
            return False
        result = grade.numerical(self.reference, (self.value, gradient), self.tolerances)
        return result["label"] == "agreement"


def observe(row, pair, point, old):
    x = np.array(point, dtype=float)
    v, u = internal(pair, x)
    value, gradient = authority.original(pair, x)
    np.testing.assert_allclose(v, value, rtol=0, atol=1e-12)
    np.testing.assert_allclose(old @ u, gradient, rtol=0, atol=1e-12)
    return Observation(x, v, u, authority.truth(pair, x), row["execution"]["tolerances"])


def strategies(row, old, witness):
    jac, _ = checker._coordinates(row["candidate"], row["source"]["parameters"])
    chain = {"matrix": jac.T.tolist()}
    edits = dict(unchanged="unchanged", always_chain=chain,
                 chain_on_failure="unchanged", fit_one_witness="unchanged")
    if witness is not None:
        u = witness.internal_gradient
        target = witness.reference[1]
        if u @ u == 0:
            raise ValueError("A linear multiplier cannot correct this witness")
        # Minimum Frobenius-norm change that maps u to the target gradient.
        fitted = old + np.outer(target - old @ u, u) / (u @ u)
        edits.update(chain_on_failure=chain, fit_one_witness={"matrix": fitted.tolist()})
    return edits


def evaluate(row, pair, record, submission):
    if pair["source_contract"] != row["source"] or pair["blind_candidate"] != row["candidate"]:
        raise ValueError("Visible and executable case descriptions disagree")
    old = original_matrix(row)
    discovery = [observe(row, pair, x, old)
                 for x in probes.points(row, salt="discovery", count=20)]
    slot = next((i for i, p in enumerate(discovery, 1) if not p.passes(old)), None)
    witness = discovery[slot - 1] if slot is not None else None
    edits = strategies(row, old, witness)
    if submission is not None:
        edits["submission"] = submission[row["id"]]
    # Each edit is fixed before any follow-up input is scored.
    matrices = {name: decode(edit, old) for name, edit in edits.items()}
    affected = pair["verdict"] == "verified_mismatch"
    if affected != (witness is not None) or len(discovery) != 20:
        raise ValueError(f"Discovery did not reproduce for {row['id']}")
    if affected:
        checks = record["repair"]["checks"]
        if (len(checks) != 17 or checks[0]["kind"] != "predicted_witness"
                or not np.array_equal(witness.x, checks[0]["x"])
                or len({tuple(p["x"]) for p in checks}) != 17):
            raise ValueError(f"Invalid archived repair challenge for {row['id']}")
        tests = [witness] + [observe(row, pair, p["x"], old) for p in checks[1:]]
    else:
        tests = discovery
    trials = {}
    for name, matrix in matrices.items():
        outcomes = [p.passes(matrix) for p in tests]
        trials[name] = dict(changed=not np.array_equal(matrix, old), edit=edits[name],
                            outcomes=outcomes, passed_all=all(outcomes))
    return dict(id=row["id"], pair_id=pair["pair_id"], affected=affected, split=pair["split"],
                group=pair["root_cause_group"] if affected else None, witness_slot=slot,
                original_matrix=old.tolist(), points=[p.x.tolist() for p in tests], trials=trials)


def run(cases, submission=None):
    pairs = score.archived_labels()
    records = {r["pair_id"]: r for r in rows(ADJUDICATIONS)}
    results = []
    for bid, row in cases.items():
        pair = pairs[bid][0]
        results.append(evaluate(row, pair, records[pair["pair_id"]], submission))
    affected = [r for r in results if r["affected"]]
    controls = [r for r in results if not r["affected"]]
    if len(affected) != 23 or len(controls) != 38:
        raise ValueError("Unexpected counts for explicitly mapped cases")
    summary = {}
    for name in results[0]["trials"]:
        a = [r["trials"][name] for r in affected]
        c = [r["trials"][name] for r in controls]
        summary[name] = dict(witness_passes=sum(t["outcomes"][0] for t in a),
                             follow_up_passes=sum(sum(t["outcomes"][1:]) for t in a),
                             complete_repairs=sum(t["passed_all"] for t in a),
                             controls_changed=sum(t["changed"] for t in c),
                             controls_passing=sum(t["passed_all"] for t in c))
    return dict(scope="Post hoc matrix repair on one native representative per visible case. "
                      "Affected cases use the discovery witness and 16 archived follow-ups. "
                      "Controls use the 20 discovery probes.",
                cases=len(cases), affected=len(affected), controls=len(controls),
                groups=Counter(r["group"] for r in affected), summary=summary, cases_detail=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submission", type=Path, help="Score a JSON file of matrix edits")
    mode.add_argument("--template", type=Path, help="Write the list of eligible IDs with no edits and exit")
    parser.add_argument("--output", type=Path, help="Save full results, including input-level outcomes")
    args = parser.parse_args()
    cases = {r["id"]: r for r in rows(RELEASE / "blind/cases.jsonl") if eligible(r)}
    if len(cases) != 61:
        raise ValueError("Unexpected number of explicitly mapped cases")
    if args.template:
        emit(dict.fromkeys(cases, "unchanged"), args.template)
        return
    submitted = read_submission(args.submission, cases) if args.submission else None
    report = run(cases, submitted)
    if args.output:
        emit(report, args.output)
    emit({k: v for k, v in report.items() if k != "cases_detail"}, None)


if __name__ == "__main__":
    main()
