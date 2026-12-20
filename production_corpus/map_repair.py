"""Replay the mapped-scale repair in original coordinates, including archived controls."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quantum_gradient_corpus/src"))
from qgc import engine

OUTPUT = ROOT / "production_corpus/output/map_repair.json"
BELL = "681f72317b7fbf1e24b82121c99805a6eb6ba4e18eb3ef539600a835d6750ebf"
SINGLE = "9887f4710a74fcb6945dbf4b8a7e8e0003d0ca4d7b1adc05f10b25fcb822d266"


def repair(source, config):
    """Keep the lowerer's affine map and select its full-Jacobian pullback."""
    engine.validate_candidate(config, source)
    if config["fault"] != "mapped_scale" or config["parameter_map"] is None:
        raise ValueError("expected a mapped_scale candidate with an explicit map")
    replacement = deepcopy(config)
    replacement["fault"] = None
    return engine.validate_candidate(replacement, source)


def closed_form(source_hash, point):
    if source_hash == SINGLE:
        phase = 2 * point["a"] + math.pi / 4
        return math.sin(phase), [2 * math.cos(phase)]
    if source_hash != BELL:
        raise ValueError("closed form is only established for the two archived source hashes")
    b = point["b"]
    phase = point["a"] + b / 2
    da = -math.sin(phase) * math.cos(b)
    return math.cos(phase) * math.cos(b), [da, da / 2 - math.cos(phase) * math.sin(b)]


def equal(result, reference, atol=1e-11):
    return abs(result[0] - reference[0]) < atol and np.allclose(
        result[1], reference[1], atol=atol, rtol=0.
    )


def result_dict(value_gradient):
    value, gradient = value_gradient
    return {"value": value, "gradient": gradient}


def check_point(source_hash, source, original, replacement, point, rows=()):
    analytic = closed_form(source_hash, point)
    tangent = engine.oracle(source, point)
    shifts = engine.high_precision_reference(source, point)
    before = engine.candidate_result(source, original, point)
    after = engine.candidate_result(source, replacement, point)
    if not all(equal(result, analytic) for result in (tangent, shifts, after)):
        raise ValueError(f"source oracle or repaired derivative disagrees at {point}")
    if abs(before[0] - analytic[0]) >= engine.TOLERANCES["value_atol"]:
        raise ValueError(f"unexpected forward discrepancy at {point}")
    # Reproduce the actual saved answers and their checked references.
    for row in rows:
        observation = (row["observed_value"], row["observed_gradient"])
        archived_reference = (row["expected_value"], row["expected_gradient"])
        if row["candidate_config"] == original:
            replay = before
        elif row["candidate_config"] == replacement:
            replay = after
        else:
            replay = engine.candidate_result(source, row["candidate_config"], point)
        if not equal(replay, observation) or not equal(archived_reference, analytic):
            raise ValueError(f"archive replay disagreement for {row['case_id']}")
    before_agrees = np.allclose(before[1], analytic[1],
                                atol=engine.TOLERANCES["gradient_atol"],
                                rtol=engine.TOLERANCES["gradient_rtol"])
    return {
        "assignment": point,
        "archived_case_ids": [row["case_id"] for row in rows],
        "source_closed_form": result_dict(analytic),
        "source_dense_tangent": result_dict(tangent),
        "source_60_digit_occurrence_shift": result_dict(shifts),
        "before": result_dict(before),
        "after": result_dict(after),
        "before_label": "sampled_agreement" if before_agrees else "silent_gradient_mismatch",
        "after_label": "sampled_agreement",
    }


def execution_trace(source, config, point):
    """Observe the actual adapter's mapped argument, gradient, Jacobian and transform calls."""
    import pennylane as qml

    raw_grad = qml.grad
    raw_pullback = engine._pullback
    trace = {"applied_transforms_in_order": []}

    def traced_grad(*args, **kwargs):
        derivative = raw_grad(*args, **kwargs)

        def record(coords):
            grad = derivative(coords)
            trace["differentiated_coordinates"] = np.asarray(coords).tolist()
            trace["mapped_gradient"] = np.asarray(grad).tolist()
            return grad

        return record

    def traced_pullback(matrix, fault):
        used = raw_pullback(matrix, fault)
        trace["forward_map_matrix"] = matrix.tolist()
        trace["matrix_used_for_pullback"] = used.tolist()
        return used

    def traced_transform(name, transform):
        def apply(qnode):
            trace["applied_transforms_in_order"].append(name)
            return transform(qnode)
        return apply

    with ExitStack() as stack:
        stack.enter_context(patch.object(qml, "grad", traced_grad))
        stack.enter_context(patch.object(engine, "_pullback", traced_pullback))
        for name in config["transforms"]:
            transform = getattr(qml.transforms, name)
            stack.enter_context(patch.object(qml.transforms, name, traced_transform(name, transform)))
        result = engine.candidate_result(source, config, point)
    if trace["applied_transforms_in_order"] != config["transforms"]:
        raise ValueError("transform dispatch mismatch")
    pulled = np.array(trace["matrix_used_for_pullback"]).T @ trace["mapped_gradient"]
    if not equal(result, (result[0], pulled)) or not equal(result, engine.candidate_result(source, config, point)):
        raise ValueError("traced and uninstrumented executions disagree")
    trace["returned_original_gradient"] = result[1]
    return trace


def replay_checks(source_hash, source, pair, checks):
    """Recompute the repair and compare the recorded outputs at every input."""
    original = pair["original"]
    replacement = repair(source, original)
    if replacement != pair["replacement"]:
        raise ValueError("Recorded repair differs from the full-Jacobian correction")
    for saved in checks:
        point = saved["assignment"]
        result = check_point(source_hash, source, original, replacement, point)
        for stage in ("before", "after"):
            actual, expected = result[stage], saved[stage]
            if result[stage + "_label"] != saved[stage + "_label"] or not equal(
                (actual["value"], actual["gradient"]), (expected["value"], expected["gradient"])
            ):
                raise ValueError(f"{stage} result changed at {point}")


def replay():
    archive = json.loads(OUTPUT.read_text(encoding="utf-8"))
    pairs = {p["source_hash"]: p for p in archive["original_pairs"]}
    if set(pairs) != {SINGLE, BELL}:
        raise ValueError("Expected both historical mapped-scale examples")
    for key, pair in pairs.items():
        replay_checks(key, pair["source_ir"], pair, pair["checks"])

    bell = pairs[BELL]
    source = bell["source_ir"]
    mixed = archive["auxiliary_control"]
    replay_checks(BELL, source, mixed, [mixed["check"]])

    points = {case_id: row["assignment"] for row in bell["checks"] for case_id in row["archived_case_ids"]}
    workaround = archive["historical_map_removing_workaround"]
    for case_id in workaround["verified_case_ids"]:
        point = points[case_id]
        if not equal(engine.candidate_result(source, workaround["config"], point), closed_form(BELL, point)):
            raise ValueError(f"Map-removing workaround disagrees at {point}")

    witness = points[archive["original_witness_id"]]
    for stage, variant in (("before", "original"), ("after", "replacement")):
        trace = execution_trace(source, bell[variant], witness)
        saved = archive["trace_at_original_witness"][stage]
        for name, value in trace.items():
            if name == "applied_transforms_in_order":
                if value != saved[name]:
                    raise ValueError(f"{stage} transform order changed")
            else:
                np.testing.assert_allclose(value, saved[name], rtol=0, atol=1e-11, err_msg=f"{stage} {name}")
    count = sum(len(p["checks"]) for p in pairs.values())
    print(f"Verified {count} mapped-scale tests, the mixed-map control, "
          f"{len(workaround['verified_case_ids'])} workaround tests and both witness traces.")


if __name__ == "__main__":
    replay()
