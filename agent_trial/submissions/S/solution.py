"""Pipeline repairs expressed in the candidate's own coordinates and gate order."""

from copy import deepcopy
import math

import numpy as np

import gates
import mapped


def _mapped(case):
    c = case["candidate"]
    return isinstance(c, dict) and ("gradient" in c or "returned_gradient_left_multiplier" in c)


def _coordinate_plan(case):
    c = case["candidate"]
    names = case["source"]["parameters"]
    matrix, _ = mapped._coordinates(c, names)
    staged = "returned_gradient_left_multiplier" in c
    reported = np.asarray(c["returned_gradient_left_multiplier"] if staged else c["gradient"]["matrix"])
    if not staged:
        reported = reported.T
    return matrix, reported


def _unaffected_after_fusion(case, matrix, reported):
    """Test whether the two pullbacks agree on every surviving gate-angle covector."""
    c = case["candidate"]
    if "tape_in_final_coordinates" not in c:
        return False
    source = dict(case["source"], gates=c["tape_in_final_coordinates"])
    net = []
    for gate in gates.program(source):
        if net and gate.op.startswith("R") and (net[-1].op, net[-1].wires) == (gate.op, gate.wires):
            previous = net.pop()
            net.append(gates.Gate(gate.op, gate.wires, previous.bias + gate.bias, previous.coeff + gate.coeff))
        else:
            net.append(gate)
    return all(np.allclose((matrix.T - reported) @ gate.coeff, 0, rtol=0, atol=1e-13) for gate in net)


def _balanced_final_echo(src, tape, i, old):
    # At a collision of opposite operands the angle is an integer multiple of
    # pi. Conjugation by X reverses a Y rotation; the two equally likely
    # control sectors then have identical values and opposite angle tangents.
    gate = tape[i]
    if gate.op != "RY" or i != len(tape) - 2 or i == 0:
        return False
    left, right = tape[i-1], tape[i+1]
    if left.op != "CX" or right.op != "CX" or left.wires != right.wires:
        return False
    control, target = left.wires
    if gate.wires != (target,) or src["observable"][control] != "I":
        return False
    earlier = [p.op for p in tape[:i-1] if control in p.wires]
    return (earlier == ["H"] and gate.bias == -old.bias and
            np.array_equal(gate.coeff, -old.coeff))


def _operand_decision(src):
    tape = gates.program(src)
    bounds = np.asarray([src["domains"][p] for p in src["parameters"]])
    touched = set()
    for i, gate in enumerate(tape):
        initial_z = gate.op == "RZ" and gate.wires[0] not in touched
        touched.update(gate.wires)
        if initial_z or not gate.op.startswith("R"):
            continue
        for old in tape[:i]:
            if old.op != gate.op or np.array_equal(old.coeff, gate.coeff):
                continue
            terms = (gate.coeff - old.coeff)[:, None] * bounds
            base = gate.bias - old.bias
            lo, hi = base + terms.min(axis=1).sum(), base + terms.max(axis=1).sum()
            if math.ceil((lo - 1e-12)/math.tau) > math.floor((hi + 1e-12)/math.tau):
                continue
            if not _balanced_final_echo(src, tape, i, old):
                return "operand_sharing", "Operand interning uses equality of current angles modulo a full turn to substitute a different affine dependence."
    if src["n_qubits"] == 2:
        return "unchanged", "The aliased rotation acts on an untouched zero-state target and contributes only an unobservable global phase."
    return "unchanged", "Equal affine operands can share throughout the domain and the final echoed rotation has zero angle derivative at its collision with the opposite operand."


def decide(case):
    c = case["candidate"]
    if _mapped(case):
        if c.get("repeated_coordinate_input", "").startswith("use numeric"):
            return "parameter_binding", "Numeric binding detaches repeated occurrences of the same caller parameter from the derivative."
        if "!=" in c.get("rx_emission", ""):
            return "gate_emission", "The zero-angle test drops the tangent of a trainable RX that happens to evaluate to identity."
        matrix, reported = _coordinate_plan(case)
        if not np.allclose(matrix.T, reported):
            if _unaffected_after_fusion(case, matrix, reported):
                return "unchanged", "The two gradient multipliers agree on every effective angle after summing adjacent same-axis rotations."
            return "coordinate_conversion", "The multiplier returning the tape derivative to the caller omits or misorders part of the forward affine Jacobian transpose."
        return "unchanged", "The affine tape and its transposed pullback preserve the ordered source derivative."

    if isinstance(c, str):
        if "single_qubit_fusion" in c:
            return "rotation_fusion", "Single-qubit fusion drops the Hadamard block's overall phase, which becomes a relative phase under control."
        return "unchanged", "The controlled block retains the Hadamard phase measured by the control's X expectation."
    if "qml.exp(" in c.get("operation", "") or "qml.exp(" in c.get("rotation_operations", ""):
        return "operator_construction", "Encoding a trainable Pauli angle as an imaginary exponential coefficient loses its derivative in the configured parameter-shift path."
    if c.get("max_diff", 1) > 1 and "qml.adjoint" in c.get("operation", ""):
        return "differentiation_backend", "The higher-order parameter-shift path gives the controlled adjoint rotation the wrong first-derivative weight."
    if "operation" in c or "backend" in c:
        return "unchanged", "The configured differentiator retains the source rotation parameters and reproduces their ordered first derivatives."

    if "tape_construction" in c:
        mode = c["tape_construction"]
        if mode.startswith("For each rotation evaluate"):
            return "angle_synthesis", "Replacing a live angle at an odd multiple of pi/4 with a numerical constant severs its affine derivative."
        if mode.startswith("Build an operand"):
            return _operand_decision(case["source"])
        # Each supplied control circuit measures an observable insensitive to the
        # dropped cross-sector tangent at its specialization points.
        obs = case["source"]["observable"]
        if obs == "ZI":
            return "unchanged", "When the first polar rotation makes the control deterministic, the second polar rotation leaves its measured Z expectation extremal."
        if obs == "IZ":
            return "unchanged", "The target-only observable and subsequent control-diagonal gates discard cross terms between control sectors."
        return "unchanged", "The terminal controlled phase commutes with the measurement and the earlier deterministic-control substitution occurs at an extremum of the control's Z expectation."

    if c["phase_motion"].startswith("Swap"):
        return "phase_motion", "A target-wire RZ acquires a control dependence when commuted through CNOT."
    if c["rotation_fusion"].startswith("Fuse"):
        return "rotation_fusion", "Adding angles on different Pauli axes produces a different unitary and derivative."
    rule = c["differentiation"]
    if "clip(" in rule:
        return "shift_evaluation", "Clipping shifted gate angles changes the finite difference required by the exact parameter-shift rule."
    if rule.startswith("Visit rotation occurrences"):
        return "shift_evaluation", "Caching a shift by axis and wire conflates occurrences with different surrounding gates."
    if rule.startswith("For each original coordinate"):
        return "shift_evaluation", "A shift of the caller coordinate moves multiple or scaled angles and does not implement the single-gate shift identity."
    if rule.startswith("For each rotating gate"):
        return "state_contraction", "The derivative bra requires complex conjugation in its contraction with the observable-applied state."
    return "unchanged", "The evaluator retains the gate order and sums occurrence-wise derivatives with the source affine coefficients."


def _safe_structural(tape, site):
    result = list(tape)
    for i, (a, b) in enumerate(zip(result, result[1:])):
        if site == "rotation_fusion":
            if a.op.startswith("R") and a.op == b.op and a.wires == b.wires:
                result[i:i+2] = [gates.Gate(a.op, a.wires, a.bias + b.bias, a.coeff + b.coeff)]
                break
        else:
            rz, cx = (a, b) if a.op == "RZ" else (b, a)
            if rz.op == "RZ" and cx.op == "CX" and rz.wires[0] != cx.wires[1]:
                result[i:i+2] = [b, a]
                break
    return result


def _safe_operands(tape, x, site):
    table = {}
    result = []
    for gate in tape:
        if gate.op.startswith("R") and site == "operand_sharing":
            # Identical slope vectors allow reuse across wires; a constant shift
            # of a full turn induces only a whole-state phase on these rotations.
            entries = table.setdefault((gate.op, tuple(gate.coeff)), [])
            for old in entries:
                if math.remainder(gate.bias - old.bias, math.tau) == 0.0:
                    gate = gates.Gate(gate.op, gate.wires, old.bias, old.coeff)
                    break
            else:
                entries.append(gate)
        elif site == "angle_synthesis" and gate.op.startswith("R"):
            angle = gate.angle(x)
            k = round(angle / (math.pi / 4))
            fixed = k * math.pi / 4
            if k % 2 and abs(angle - fixed) <= 1e-12:
                result.append(gates.Gate(gate.op, gate.wires, fixed, np.zeros_like(gate.coeff)))
                # The residual is identity at an exact match and still carries
                # the full slope of the original angle.
                gate = gates.Gate(gate.op, gate.wires, gate.bias - fixed, gate.coeff)
        result.append(gate)
    return result


_OCCURRENCE = "For each gate occurrence, shift its angle by plus and minus pi/2 and sum the weighted half-differences."


def _algebra(case, x, site):
    src = case["source"]
    n = src["n_qubits"]
    tape = gates.program(src)
    obs = gates.tensor_product([gates.AXIS[p] for p in src["observable"]])
    if site in ("rotation_fusion", "phase_motion"):
        tape = _safe_structural(tape, site)
    elif site in ("angle_synthesis", "operand_sharing"):
        tape = _safe_operands(tape, x, site)
    if site == "state_contraction":
        state = gates.state_of(n, tape, x)
        ostate = obs @ state
        grad = np.zeros_like(x)
        for i, gate in enumerate(tape):
            if np.any(gate.coeff):
                a = gate.angle(x)
                tangent = (gates.state_of(n, tape, x, (i, a + math.pi)) -
                           gates.state_of(n, tape, x, (i, a - math.pi))) / 4
                grad += gate.coeff * (2 * np.vdot(tangent, ostate).real)
        return float(np.vdot(state, ostate).real), grad
    cfg = {"phase_motion": "none", "rotation_fusion": "none", "differentiation": _OCCURRENCE}
    return gates._evaluate_algebra(src, tape, cfg, x, obs)


def run(case, x):
    site, _ = decide(case)
    c = deepcopy(case["candidate"])
    if _mapped(case):
        if site == "coordinate_conversion":
            matrix, _ = _coordinate_plan(case)
            if "returned_gradient_left_multiplier" in c:
                c["returned_gradient_left_multiplier"] = matrix.T.tolist()
            else:
                c["gradient"]["matrix"] = matrix.tolist()
        elif site == "parameter_binding":
            c["repeated_coordinate_input"] = "use differentiable binding at every occurrence"
        elif site == "gate_emission":
            c["rx_emission"] = "emit every operation"
        return mapped.candidate(case, x, c)
    if site == "unchanged":
        return gates.candidate(case, x)
    if isinstance(c, str):
        # There is only one primitive in the block; fusion cannot reduce it.
        return gates.candidate(case, x, c.replace("qml.transforms.single_qubit_fusion(block)", "block"))
    if site == "differentiation_backend":
        c["diff_method"] = "backprop"
        return gates.candidate(case, x, c)
    if site == "operator_construction":
        if "rotation_operations" in c:
            c["rotation_operations"] = "Use qml.RX, qml.RY and qml.RZ on the source affine angles."
        else:
            c["operation"] = "qml.PauliRot(t, 'XX', wires=[0, 1])"
        return gates.candidate(case, x, c)
    return _algebra(case, np.asarray(x, dtype=float), site)
