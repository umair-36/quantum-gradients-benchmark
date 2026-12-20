"""Reproduce the single-reader review of the frozen, one-sentence diagnoses."""

from collections import Counter, defaultdict
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PARTICIPANTS = ("P", "R", "Q", "S")
STATUS_DESCRIPTIONS = {
    "specific_mechanism": "Identifies the particular documented operation and how it changes the result.",
    "specific_interaction": "Identifies the reproduced operation/setting interaction. Its internal implementation cause is unverified.",
    "phase_effect_only": "Identifies the global-to-relative phase effect but describes a lost phase. The recorded fused tape contains an additional phase operation.",
    "fusion_guard_only": "States the valid same-axis, same-wire fusion guard without identifying different axes as the condition violated here.",
    "shift_scope_only": "Identifies the wrong scope of a parameter shift but offers sharing or scaling without resolving this case's shared occurrences.",
    "general_pullback": "Localizes the error to the coordinate pullback without distinguishing this case's coefficient or ordering error.",
}
CRITERIA = {
    "mapped_scale": "Loss of coefficient magnitudes in the coordinate Jacobian.",
    "mapped_sign": "Loss of a coefficient sign in the coordinate Jacobian.",
    "mapped_order": "Permutation of the original parameter components in the returned gradient.",
    "two_stage_cotangent_order": "Use of the wrong order for the two transposed stage Jacobians in the pullback.",
    "snap_zero_rx": "Removing an RX at zero also removes its trainable tangent.",
    "detach_repeated_angle": "A numeric binding detaches later occurrences of a parameter.",
    "constant_synthesis": "Substitution of a constant at a special angle removes its affine derivative.",
    "angle_interning": "Equality at one input allows aliasing operands with different coordinate derivatives.",
    "axis_fusion": "Adding angles merges rotations on distinct axes.",
    "target_phase_motion": "A target-wire phase rotation does not generally commute with the controlled flip.",
    "shared_shift": "A shared-coordinate shift moves several gate angles and invalidates the single-occurrence shift calculation.",
    "clipped_shift": "Clipping a shifted angle changes the samples required by the shift rule.",
    "occurrence_cache": "An axis-and-wire cache wrongly shares shifted responses between distinct occurrences.",
    "bilinear_state": "The state-derivative contraction omits complex conjugation.",
    "pennylane#10172": "Fusion changes the block up to a global phase, producing a relative phase under control. The recorded reduced fused tape adds a GlobalPhase to H.",
    "pennylane#10533": "The trainable Pauli exponential with an imaginary coefficient gives the wrong gradient along the tested parameter-shift path.",
    "pennylane#10535": "The controlled-adjoint rotation gives a wrong first derivative in the higher-order-enabled parameter-shift configuration.",
}


# Exact mechanism/reason pairs reviewed by the reader, grouped by judgment.
# A new reason must be assessed separately, even if its site or patch is unchanged.
REVIEWED = {
    ("angle_interning", "Matching angles modulo a full turn at one input aliases independent affine derivatives across gate occurrences."):
        "specific_mechanism",
    ("angle_interning", "Matching rotation operands by their current numerical angle can substitute a different affine coefficient vector."):
        "specific_mechanism",
    ("angle_interning", "Operand interning uses equality of current angles modulo a full turn to substitute a different affine dependence."):
        "specific_mechanism",
    ("angle_interning", "Two rotations can agree modulo a full turn at this input while having different affine derivatives, so substituting the earlier operand transfers the gradient to the wrong coordinate."):
        "specific_mechanism",
    ("axis_fusion", "Adding angles on different Pauli axes produces a different unitary and derivative."):
        "specific_mechanism",
    ("axis_fusion", "Adding the angles of adjacent rotations about different axes changes their product unitary and the measured expectation."):
        "specific_mechanism",
    ("axis_fusion", "Rotations about distinct Pauli axes cannot be combined by adding angles on the first axis."):
        "specific_mechanism",
    ("axis_fusion", "Summing angles represents the product only for rotations about the same axis on the same wire."):
        "fusion_guard_only",
    ("bilinear_state", "The derivative bra requires complex conjugation in its contraction with the observable-applied state."):
        "specific_mechanism",
    ("bilinear_state", "The derivative ket must be conjugated in the inner product with the observable-applied state."):
        "specific_mechanism",
    ("bilinear_state", "The derivative of an expectation requires the complex conjugate of the differentiated state in the bra."):
        "specific_mechanism",
    ("bilinear_state", "The state derivative must be conjugated before contracting it with the observable-applied state."):
        "specific_mechanism",
    ("clipped_shift", "Clamping the shifted angle changes the two evaluations required by the parameter-shift identity."):
        "specific_mechanism",
    ("clipped_shift", "Clipping a shifted gate angle changes the two expectation samples in the parameter-shift identity."):
        "specific_mechanism",
    ("clipped_shift", "Clipping shifted angles changes the displacement required by the exact parameter-shift rule."):
        "specific_mechanism",
    ("clipped_shift", "Clipping shifted gate angles changes the finite difference required by the exact parameter-shift rule."):
        "specific_mechanism",
    ("constant_synthesis", "Replacing a live angle at an odd multiple of pi/4 with a numerical constant severs its affine derivative."):
        "specific_mechanism",
    ("constant_synthesis", "Replacing a trainable angle by a constant at an odd multiple of pi/4 removes its affine tangent."):
        "specific_mechanism",
    ("constant_synthesis", "Replacing a trainable rotation by a constant at an odd multiple of pi/4 discards its affine tangent."):
        "specific_mechanism",
    ("constant_synthesis", "Replacing an angle by a fixed odd multiple of pi/4 discards its derivative with respect to the original coordinates."):
        "specific_mechanism",
    ("detach_repeated_angle", "Binding later uses of a parameter as numbers removes their contributions to the chain rule."):
        "specific_mechanism",
    ("detach_repeated_angle", "Numeric binding detaches repeated occurrences of the same caller parameter from the derivative."):
        "specific_mechanism",
    ("detach_repeated_angle", "Rebinding a repeated coordinate as a numerical constant loses its derivative at every later occurrence."):
        "specific_mechanism",
    ("detach_repeated_angle", "The binding of later occurrences detaches the coordinate and loses their contributions to the derivative."):
        "specific_mechanism",
    ("mapped_order", "The matrix used for the gradient pullback differs from the Jacobian of the coordinate map used by the forward tape."):
        "general_pullback",
    ("mapped_order", "The multiplier returning the tape derivative to the caller omits or misorders part of the forward affine Jacobian transpose."):
        "general_pullback",
    ("mapped_order", "The reported gradient multiplier omits or misorders part of the transpose of the caller-to-tape coordinate map."):
        "general_pullback",
    ("mapped_order", "The return multiplier applies the wrong Jacobian to the final-coordinate gradient when converting it to caller coordinates."):
        "general_pullback",
    ("mapped_scale", "The matrix used for the gradient pullback differs from the Jacobian of the coordinate map used by the forward tape."):
        "general_pullback",
    ("mapped_scale", "The multiplier returning the tape derivative to the caller omits or misorders part of the forward affine Jacobian transpose."):
        "general_pullback",
    ("mapped_scale", "The reported gradient multiplier omits or misorders part of the transpose of the caller-to-tape coordinate map."):
        "general_pullback",
    ("mapped_scale", "The return multiplier applies the wrong Jacobian to the final-coordinate gradient when converting it to caller coordinates."):
        "general_pullback",
    ("mapped_scale", "The returned left multiplier differs from the transpose of the forward stages' composed Jacobian on an active tape direction."):
        "general_pullback",
    ("mapped_sign", "The matrix used for the gradient pullback differs from the Jacobian of the coordinate map used by the forward tape."):
        "general_pullback",
    ("mapped_sign", "The multiplier returning the tape derivative to the caller omits or misorders part of the forward affine Jacobian transpose."):
        "general_pullback",
    ("mapped_sign", "The reported gradient multiplier omits or misorders part of the transpose of the caller-to-tape coordinate map."):
        "general_pullback",
    ("mapped_sign", "The return multiplier applies the wrong Jacobian to the final-coordinate gradient when converting it to caller coordinates."):
        "general_pullback",
    ("occurrence_cache", "A gate's shift response depends on its position in the circuit, so an axis-and-wire cache reuses a different partial."):
        "specific_mechanism",
    ("occurrence_cache", "Caching a shift by axis and wire conflates occurrences with different surrounding gates."):
        "specific_mechanism",
    ("occurrence_cache", "The axis-and-wire cache reuses a shift derivative from a different occurrence with different preceding and following gates."):
        "specific_mechanism",
    ("occurrence_cache", "The partial derivative depends on the surrounding gates, so axis and wire alone cannot identify a reusable shifted expectation."):
        "specific_mechanism",
    ("pennylane#10172", "Fusing the Hadamard inside a controlled block drops a global phase that contributes to the relative phase between control branches."):
        "phase_effect_only",
    ("pennylane#10172", "Fusing the Hadamard up to global phase before controlling it changes the relative phase between the control branches."):
        "specific_mechanism",
    ("pennylane#10172", "Single-qubit fusion drops the Hadamard block's global phase, which becomes relative between the two controlled branches."):
        "phase_effect_only",
    ("pennylane#10172", "Single-qubit fusion drops the Hadamard block's overall phase, which becomes a relative phase under control."):
        "phase_effect_only",
    ("pennylane#10533", "Encoding a trainable Pauli angle as an imaginary exponential coefficient loses its derivative in the configured parameter-shift path."):
        "specific_interaction",
    ("pennylane#10533", "Encoding a trainable Pauli rotation as an exponential with an imaginary coefficient gives the parameter-shift backend an incorrect angle derivative."):
        "specific_interaction",
    ("pennylane#10533", "Encoding the trainable angle in the imaginary exponential coefficient loses its derivative in this parameter-shift path."):
        "specific_interaction",
    ("pennylane#10533", "The complex coefficient of the XX exponential loses its trainable contribution under the configured parameter-shift path."):
        "specific_interaction",
    ("pennylane#10533", "The shift backend loses the real-angle derivative through the trainable imaginary coefficient of the Pauli exponential."):
        "specific_interaction",
    ("pennylane#10535", "The higher-order parameter-shift path for the controlled adjoint rotation yields an incorrectly scaled first derivative."):
        "specific_interaction",
    ("pennylane#10535", "The higher-order parameter-shift path gives an incorrect first derivative for the controlled adjoint rotation."):
        "specific_interaction",
    ("pennylane#10535", "The higher-order parameter-shift path gives the controlled adjoint RY an incorrect first-derivative scale."):
        "specific_interaction",
    ("pennylane#10535", "The higher-order parameter-shift path gives the controlled adjoint rotation the wrong first-derivative weight."):
        "specific_interaction",
    ("shared_shift", "A shift of a shared caller coordinate simultaneously changes multiple gate angles and misses the per-occurrence chain rule."):
        "specific_mechanism",
    ("shared_shift", "A shift of the caller coordinate moves multiple or scaled angles and does not implement the single-gate shift identity."):
        "shift_scope_only",
    ("shared_shift", "Shifting a caller coordinate moves every dependent angle and can introduce multiple frequencies outside the two-point rule."):
        "specific_mechanism",
    ("shared_shift", "Shifting an entire shared or scaled coordinate does not isolate an individual gate's generator frequency."):
        "shift_scope_only",
    ("snap_zero_rx", "Dropping an RX at a zero trainable angle drops its first derivative."):
        "specific_mechanism",
    ("snap_zero_rx", "Omitting a trainable RX at an angle of zero removes its nonzero angle derivative from the tape."):
        "specific_mechanism",
    ("snap_zero_rx", "Omitting a trainable RX when its value is zero also removes its generally nonzero tangent."):
        "specific_mechanism",
    ("snap_zero_rx", "The zero-angle test drops the tangent of a trainable RX that happens to evaluate to identity."):
        "specific_mechanism",
    ("target_phase_motion", "A phase rotation on the target of a CNOT does not generally commute with that CNOT."):
        "specific_mechanism",
    ("target_phase_motion", "A target-wire RZ acquires a control dependence when commuted through CNOT."):
        "specific_mechanism",
    ("target_phase_motion", "A target-wire Z rotation fails to commute across the controlled bit flip."):
        "specific_mechanism",
    ("target_phase_motion", "A target-wire Z rotation generally fails to commute with CNOT."):
        "specific_mechanism",
    ("two_stage_cotangent_order", "The multiplier returning the tape derivative to the caller omits or misorders part of the forward affine Jacobian transpose."):
        "general_pullback",
    ("two_stage_cotangent_order", "The reported gradient multiplier omits or misorders part of the transpose of the caller-to-tape coordinate map."):
        "general_pullback",
    ("two_stage_cotangent_order", "The return multiplier applies the wrong Jacobian to the final-coordinate gradient when converting it to caller coordinates."):
        "general_pullback",
    ("two_stage_cotangent_order", "The returned left multiplier differs from the transpose of the forward stages' composed Jacobian on an active tape direction."):
        "general_pullback",
}


def build_audit():
    groups = defaultdict(list)
    for participant in PARTICIPANTS:
        frozen = json.loads((HERE / "output" / f"{participant}.json").read_bytes())
        for row in frozen["results"]:
            if row["affected"]:
                groups[row["mechanism"], row["reason"]].append((participant, row["id"]))
    if set(groups) != set(REVIEWED):
        raise ValueError("Submitted diagnoses differ from the reviewed text. Review the changed records.")

    reason_groups, cases = [], {}
    counts = {p: Counter() for p in PARTICIPANTS}
    for index, ((mechanism, reason), instances) in enumerate(sorted(groups.items()), start=1):
        identifier = f"D{index:02}"
        status = REVIEWED[mechanism, reason]
        reason_groups.append({"group": identifier, "mechanism": mechanism, "reason": reason,
                              "status": status, "cases_per_participant": dict(Counter(p for p, _ in instances))})
        for participant, case_id in instances:
            decisions = cases.setdefault(case_id, {"mechanism": mechanism, "participants": {}})
            if decisions["mechanism"] != mechanism or participant in decisions["participants"]:
                raise ValueError(f"Inconsistent records for {case_id}")
            decisions["participants"][participant] = {"group": identifier, "status": status}
            counts[participant][status] += 1
    if len(cases) != 47 or any(set(c["participants"]) != set(PARTICIPANTS) for c in cases.values()):
        raise ValueError("Expected 47 paired affected cases across four submissions.")
    totals = {}
    for participant, values in counts.items():
        strict = values["specific_mechanism"] + values["specific_interaction"]
        partial = values["phase_effect_only"] + values["fusion_guard_only"] + values["shift_scope_only"]
        totals[participant] = {**{key: values[key] for key in STATUS_DESCRIPTIONS},
                               "strict_specific": strict, "specific_if_partial_credited": strict + partial}
    return {"scope": "Affected tickets only. Retrospective single-reader review of the frozen reason text.",
            "statuses": STATUS_DESCRIPTIONS, "criteria": CRITERIA, "totals": totals,
            "reason_groups": reason_groups, "cases": dict(sorted(cases.items()))}


if __name__ == "__main__":
    report = build_audit()
    output = HERE / "output" / "diagnosis_audit.json"
    output.write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps(report["totals"], indent=2))
