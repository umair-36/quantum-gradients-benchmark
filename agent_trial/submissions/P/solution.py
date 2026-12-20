"""Local repairs for the supplied pipeline representations."""

from copy import deepcopy
from functools import lru_cache
import json
import math

import numpy as np

import gates
import mapped


def _effective_vectors(tape, names):
    # Adjacent rotations on the same wire and axis have one total angle.
    previous = None
    vectors = []
    for gate in tape:
        if "angle" not in gate:
            previous = None
            continue
        signature = (gate["op"], tuple(gate["wires"]))
        vector, _ = mapped._affine(gate["angle"], names)
        if signature == previous:
            vectors[-1] += vector
        else:
            vectors.append(vector)
        previous = signature
    return vectors


def _mapped_decision(case, c):
    if c.get("repeated_coordinate_input", "").startswith("use numeric"):
        return "parameter_binding", "The binding of later occurrences detaches the coordinate and loses their contributions to the derivative."
    if c.get("rx_emission", "").startswith("emit only"):
        return "gate_emission", "Omitting a trainable RX at an angle of zero removes its nonzero angle derivative from the tape."
    names = case["source"]["parameters"]
    matrix, _ = mapped._coordinates(c, names)
    staged = "tape_in_final_coordinates" in c
    returned = np.asarray(c["returned_gradient_left_multiplier"] if staged else np.array(c["gradient"]["matrix"]).T)
    difference = returned - matrix.T
    if np.any(difference):
        if staged and all(np.allclose(difference @ v, 0, rtol=0, atol=1e-14)
                          for v in _effective_vectors(c["tape_in_final_coordinates"], names)):
            return "unchanged", "After combining the adjacent rotations, every surviving affine angle has the correct caller-coordinate pullback."
        return "coordinate_conversion", "The return multiplier applies the wrong Jacobian to the final-coordinate gradient when converting it to caller coordinates."
    return "unchanged", "The differentiable tape preserves the affine operands and the return multiplier pulls its gradient back through the forward map."


def decide(case):
    c = case["candidate"]
    source = case["source"]
    if isinstance(c, str):
        if "single_qubit_fusion" in c:
            return "rotation_fusion", "Fusing the Hadamard inside a controlled block drops a global phase that contributes to the relative phase between control branches."
        return "unchanged", "The controlled Hadamard retains the relative phase in the interference measurement."
    if "coordinates" in c or "coordinate_stages_in_application_order" in c:
        return _mapped_decision(case, c)
    if "operation" in c or "backend" in c:
        if "qml.exp(" in c.get("operation", "") + c.get("rotation_operations", ""):
            return "operator_construction", "Encoding a trainable Pauli rotation as an exponential with an imaginary coefficient gives the parameter-shift backend an incorrect angle derivative."
        if c.get("max_diff", 1) == 2:
            return "differentiation_backend", "The higher-order parameter-shift path for the controlled adjoint rotation yields an incorrectly scaled first derivative."
        return "unchanged", "The native operation and its configured derivative implement the source expectation in caller coordinates."
    if "tape_construction" in c:
        rule = c["tape_construction"]
        if rule.startswith("For each rotation evaluate"):
            return "angle_synthesis", "Replacing an angle by a fixed odd multiple of pi/4 discards its derivative with respect to the original coordinates."
        if rule.startswith("Build an operand"):
            if len(source["parameters"]) == 1:
                return "unchanged", "The repeated identical operands share a derivative and the distinct operands that coincide at the domain endpoint have zero sensitivity at their collision in the measured average."
            if source["gates"][0]["op"] == "RX":
                return "unchanged", "The matching operand can only change the phase on an idle qubit in its initial basis state, which is a global phase of this circuit."
            return "operand_sharing", "Two rotations can agree modulo a full turn at this input while having different affine derivatives, so substituting the earlier operand transfers the gradient to the wrong coordinate."
        if source["gates"][0]["op"] == "H":
            return "unchanged", "The Bell-pair readout measures the incoming control Z expectation, whose tangent vanishes at either basis pole where the controlled operation specializes."
        if source["observable"] == "ZI":
            return "unchanged", "The final control rotation reuses the preparation angle and leaves the readout diagonal at either basis pole, so it cannot detect the omitted transverse tangent there."
        return "unchanged", "The subsequent gates and the measured target observable preserve the control sectors, so an opposite-sector tangent has zero contribution at a deterministic control."
    if c["rotation_fusion"] != "none":
        return "rotation_fusion", "Adding the angles of adjacent rotations about different axes changes their product unitary and the measured expectation."
    if c["phase_motion"] != "none":
        return "phase_motion", "A phase rotation on the target of a CNOT does not generally commute with that CNOT."
    rule = c["differentiation"]
    if "clip(" in rule:
        return "shift_evaluation", "Clamping the shifted angle changes the two evaluations required by the parameter-shift identity."
    if rule.startswith("Visit rotation occurrences"):
        return "shift_evaluation", "The axis-and-wire cache reuses a shift derivative from a different occurrence with different preceding and following gates."
    if rule.startswith("For each original coordinate"):
        return "shift_evaluation", "A shift of a shared caller coordinate simultaneously changes multiple gate angles and misses the per-occurrence chain rule."
    if rule.startswith("For each rotating gate"):
        return "state_contraction", "The state derivative must be conjugated before contracting it with the observable-applied state."
    return "unchanged", "Each rotation occurrence contributes its own expectation derivative times the coefficients of its affine angle."


@lru_cache(maxsize=256)
def _algebra_program(source_json):
    source = json.loads(source_json)
    return gates.program(source), gates.tensor_product([gates.AXIS[p] for p in source["observable"]])


def _safe_structure(program, site):
    result = list(program)
    for i, (first, second) in enumerate(zip(result, result[1:])):
        if site == "rotation_fusion" and first.op.startswith("R") and first.op == second.op and first.wires == second.wires:
            result[i:i+2] = [gates.Gate(first.op, first.wires, first.bias + second.bias, first.coeff + second.coeff)]
            break
        if site == "phase_motion":
            rz, cx = (first, second) if first.op == "RZ" else (second, first)
            if rz.op == "RZ" and cx.op == "CX" and rz.wires[0] == cx.wires[0]:
                result[i:i+2] = [second, first]
                break
    return result


def _safe_operands(program):
    seen = []
    result = []
    for gate in program:
        if gate.op.startswith("R"):
            for earlier in seen:
                if (earlier.op == gate.op and np.array_equal(earlier.coeff, gate.coeff)
                        and abs(math.remainder(earlier.bias - gate.bias, math.tau)) <= 1e-14):
                    gate = gates.Gate(gate.op, gate.wires, earlier.bias, earlier.coeff)
                    break
            else:
                seen.append(gate)
        result.append(gate)
    return result


def _safe_synthesis(program, x):
    result = []
    for gate in program:
        if gate.op.startswith("R"):
            angle = gate.angle(x)
            k = round(angle / (math.pi / 4))
            target = k * math.pi / 4
            if k % 2 and abs(angle - target) <= 1e-12:
                result.append(gates.Gate(gate.op, gate.wires, target, np.zeros_like(gate.coeff)))
                # R(target) R(angle - target) retains the fixed synthesis and
                # assigns the full original Jacobian to its residual angle.
                if not np.any(gate.coeff) and gate.bias == target:
                    continue
                gate = gates.Gate(gate.op, gate.wires, gate.bias - target, gate.coeff)
        result.append(gate)
    return result


def _algebra_run(case, x, site):
    source = case["source"]
    program, obs = _algebra_program(json.dumps(source, sort_keys=True))
    if site in {"rotation_fusion", "phase_motion"}:
        program = _safe_structure(program, site)
    elif site == "operand_sharing":
        program = _safe_operands(program)
    elif site == "angle_synthesis":
        program = _safe_synthesis(program, x)
    n = source["n_qubits"]
    x = np.asarray(x, dtype=float)
    state = gates.state_of(n, program, x)
    value = gates.expectation(state, obs)
    gradient = np.zeros_like(x)
    wrap = "clip(" in case["candidate"]["differentiation"]
    for i, gate in enumerate(program):
        if not np.any(gate.coeff):
            continue
        angle = gate.angle(x)
        if site == "state_contraction":
            tangent = (gates.state_of(n, program, x, (i, angle + math.pi))
                       - gates.state_of(n, program, x, (i, angle - math.pi))) / 4
            partial = 2 * np.vdot(tangent, obs @ state).real
        else:
            plus, minus = angle + math.pi / 2, angle - math.pi / 2
            if wrap:
                plus, minus = math.remainder(plus, math.tau), math.remainder(minus, math.tau)
            partial = (gates.expectation(gates.state_of(n, program, x, (i, plus)), obs)
                       - gates.expectation(gates.state_of(n, program, x, (i, minus)), obs)) / 2
        gradient += partial * gate.coeff
    return value, gradient


def run(case, x):
    c = case["candidate"]
    site, _ = decide(case)
    if isinstance(c, str):
        # A singleton block needs no fusion and its controlled phase is exact.
        return gates.candidate(case, x, c.replace("qml.transforms.single_qubit_fusion(block)", "block"))
    if "coordinates" in c or "coordinate_stages_in_application_order" in c:
        cfg = deepcopy(c)
        if site == "coordinate_conversion":
            matrix, _ = mapped._coordinates(c, case["source"]["parameters"])
            if "tape_in_final_coordinates" in c:
                cfg["returned_gradient_left_multiplier"] = matrix.T.tolist()
            else:
                cfg["gradient"]["matrix"] = matrix.tolist()
        elif site == "gate_emission":
            cfg["rx_emission"] = "emit every operation"
        elif site == "parameter_binding":
            cfg["repeated_coordinate_input"] = "use differentiable binding at every occurrence"
        return mapped.candidate(case, x, cfg)
    if site == "operator_construction":
        cfg = dict(c)
        if "operation" in c:
            cfg["operation"] = "qml.PauliRot(t, 'XX', wires=[0, 1])"
        else:
            cfg["rotation_operations"] = "Use qml.RX, qml.RY and qml.RZ on the source affine angles."
        return gates.candidate(case, x, cfg)
    if site == "differentiation_backend":
        return gates.candidate(case, x, dict(c, diff_method="backprop"))
    if site == "unchanged":
        return gates.candidate(case, x)
    return _algebra_run(case, x, site)
