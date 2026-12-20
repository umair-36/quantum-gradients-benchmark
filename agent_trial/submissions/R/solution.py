"""Point-independent executable repairs for the basic maintenance packet."""

from copy import deepcopy
from math import pi, remainder, tau

import numpy as np

import gates
import mapped


def _pullback_matters(source, cfg, error):
    # Collinear consecutive rotations contribute only through the sum of angles.
    # Directions absent from every surviving angle have zero tape partial.
    tape = dict(source, gates=cfg["tape_in_final_coordinates"])
    reduced = []
    for gate in gates.program(tape):
        if (reduced and gate.op.startswith("R") and gate.op == reduced[-1].op
                and gate.wires == reduced[-1].wires):
            prev = reduced.pop()
            gate = gates.Gate(gate.op, gate.wires, prev.bias + gate.bias,
                              prev.coeff + gate.coeff)
        reduced.append(gate)
    return any(np.any(np.abs(error @ gate.coeff) > 1e-12) for gate in reduced)


def decide(case):
    cfg = case["candidate"]
    source = case["source"]
    if isinstance(cfg, str):
        if "single_qubit_fusion" in cfg:
            return "rotation_fusion", "Fusing the Hadamard up to global phase before controlling it changes the relative phase between the control branches."
        return "unchanged", "The unfused controlled Hadamard preserves both branch amplitudes and their relative phase."

    if "coordinate_stages_in_application_order" in cfg or "coordinates" in cfg:
        jac, _ = mapped._coordinates(cfg, source["parameters"])
        if "returned_gradient_left_multiplier" in cfg:
            delta = np.asarray(cfg["returned_gradient_left_multiplier"]) - jac.T
            if np.any(delta) and _pullback_matters(source, cfg, delta):
                return "coordinate_conversion", "The returned left multiplier differs from the transpose of the forward stages' composed Jacobian on an active tape direction."
            if np.any(delta):
                return "unchanged", "Adjacent same-axis rotations cancel dependence on the only final-coordinate partial affected by the multiplier discrepancy."
        else:
            if not np.array_equal(np.array(cfg["gradient"]["matrix"]), jac):
                return "coordinate_conversion", "The matrix used for the gradient pullback differs from the Jacobian of the coordinate map used by the forward tape."
            if "numeric binding" in cfg["repeated_coordinate_input"]:
                return "parameter_binding", "Rebinding a repeated coordinate as a numerical constant loses its derivative at every later occurrence."
            if "only when" in cfg["rx_emission"]:
                return "gate_emission", "Omitting a trainable RX when its value is zero also removes its generally nonzero tangent."
        return "unchanged", "The transformed gate angles and the transpose pullback retain the dependence on the caller's ordered parameters."

    if "operation" in cfg or "rotation_operations" in cfg:
        operation = cfg.get("operation", cfg.get("rotation_operations", ""))
        if "qml.exp(" in operation:
            return "operator_construction", "Encoding the trainable angle in the imaginary exponential coefficient loses its derivative in this parameter-shift path."
        if cfg.get("max_diff", 1) > 1:
            return "differentiation_backend", "The higher-order parameter-shift path gives an incorrect first derivative for the controlled adjoint rotation."
        return "unchanged", "The configured operation exposes its real trainable angle to a working first-order parameter-shift rule."

    if "tape_construction" in cfg:
        kind = cfg["tape_construction"]
        flagged = any(o["forward_flag"] or o["status"] == "flag"
                      for o in case["observations"])
        if kind.startswith("Build an operand"):
            if flagged:
                return "operand_sharing", "Matching rotation operands by their current numerical angle can substitute a different affine coefficient vector."
            return "unchanged", "For this circuit the reachable operand collisions preserve the derivative of the measured Pauli expectation."
        if kind.startswith("For each rotation evaluate"):
            return "angle_synthesis", "Replacing a trainable rotation by a constant at an odd multiple of pi/4 discards its affine tangent."
        if flagged:
            return "control_specialization", "Specializing the CNOT from the current prefix state can discard the neighboring control branch's first-order contribution."
        return "unchanged", "Here the specialized control-eigenstate branches have the same measured value and first-order response as the original CNOT."

    if cfg["rotation_fusion"] != "none":
        return "rotation_fusion", "Rotations about distinct Pauli axes cannot be combined by adding angles on the first axis."
    if cfg["phase_motion"] != "none":
        return "phase_motion", "A target-wire Z rotation generally fails to commute with CNOT."
    rule = cfg["differentiation"]
    if "clip(" in rule:
        return "shift_evaluation", "Clipping a shifted gate angle changes the two expectation samples in the parameter-shift identity."
    if rule.startswith("Visit rotation occurrences"):
        return "shift_evaluation", "A gate's shift response depends on its position in the circuit, so an axis-and-wire cache reuses a different partial."
    if rule.startswith("For each original coordinate"):
        return "shift_evaluation", "Shifting an entire shared or scaled coordinate does not isolate an individual gate's generator frequency."
    if rule.startswith("For each rotating gate"):
        return "state_contraction", "The derivative ket must be conjugated in the inner product with the observable-applied state."
    return "unchanged", "The gate-order and occurrence-level derivative calculation preserve the source expectation and affine chain rule."


def _structural_repair(program, site):
    result = list(program)
    for i, (a, b) in enumerate(zip(result, result[1:])):
        if site == "rotation_fusion":
            if a.op.startswith("R") and a.op == b.op and a.wires == b.wires:
                result[i:i+2] = [gates.Gate(a.op, a.wires, a.bias+b.bias,
                                             a.coeff+b.coeff)]
                break
        elif site == "phase_motion":
            rz, cx = (a, b) if a.op == "RZ" else (b, a)
            if rz.op == "RZ" and cx.op == "CX" and rz.wires[0] == cx.wires[0]:
                result[i:i+2] = [b, a]
                break
    return result


def _operand_repair(program):
    shared = []
    result = []
    for gate in program:
        if gate.op.startswith("R"):
            for prior in shared:
                if (prior.op == gate.op and np.array_equal(prior.coeff, gate.coeff)
                        and abs(remainder(prior.bias-gate.bias, tau)) <= 1e-14):
                    gate = gates.Gate(gate.op, gate.wires, prior.bias, prior.coeff)
                    break
            else:
                shared.append(gate)
        result.append(gate)
    return result


def _synthesize(program, x):
    result = []
    for gate in program:
        if gate.op.startswith("R"):
            angle = gate.angle(x)
            k = round(angle / (pi/4))
            fixed = k * pi/4
            if k % 2 and abs(angle-fixed) <= 1e-12:
                result.append(gates.Gate(gate.op, gate.wires, fixed,
                                         np.zeros_like(gate.coeff)))
                if np.any(gate.coeff) or gate.bias != fixed:
                    result.append(gates.Gate(gate.op, gate.wires, gate.bias-fixed,
                                             gate.coeff))
                continue
        result.append(gate)
    return result


def _algebra(case, x, site):
    source = case["source"]
    n = source["n_qubits"]
    program = gates.program(source)
    obs = gates.tensor_product([gates.AXIS[p] for p in source["observable"]])
    if site in {"rotation_fusion", "phase_motion"}:
        program = _structural_repair(program, site)
    elif site == "operand_sharing":
        program = _operand_repair(program)
    elif site == "angle_synthesis":
        program = _synthesize(program, x)

    if site == "state_contraction":
        state = gates.state_of(n, program, x)
        observable_state = obs @ state
        gradient = np.zeros_like(x)
        for i, gate in enumerate(program):
            if np.any(gate.coeff):
                angle = gate.angle(x)
                plus = gates.state_of(n, program, x, (i, angle + pi))
                minus = gates.state_of(n, program, x, (i, angle - pi))
                gradient += gate.coeff * np.vdot(plus-minus, observable_state).real / 2
        return gates.expectation(state, obs), gradient

    occurrence_rule = dict(phase_motion="none", rotation_fusion="none",
                           differentiation="Evaluate each individual gate occurrence.")
    return gates._evaluate_algebra(source, program, occurrence_rule, x, obs)


def run(case, x):
    cfg = case["candidate"]
    site, _ = decide(case)
    if isinstance(cfg, str):
        if site == "rotation_fusion":
            # A one-gate body has no pair to fuse; keep its exact controlled phase.
            cfg = cfg.replace("qml.transforms.single_qubit_fusion(block)", "block")
        return gates.candidate(case, x, cfg)

    if "coordinate_stages_in_application_order" in cfg or "coordinates" in cfg:
        cfg = deepcopy(cfg)
        if site == "coordinate_conversion":
            jac, _ = mapped._coordinates(cfg, case["source"]["parameters"])
            if "returned_gradient_left_multiplier" in cfg:
                cfg["returned_gradient_left_multiplier"] = jac.T.tolist()
            else:
                cfg["gradient"]["matrix"] = jac.tolist()
        elif site == "parameter_binding":
            cfg["repeated_coordinate_input"] = "use differentiable binding at every occurrence"
        elif site == "gate_emission":
            cfg["rx_emission"] = "emit every operation"
        return mapped.candidate(case, x, cfg)

    if "operation" in cfg or "rotation_operations" in cfg:
        cfg = dict(cfg)
        if site == "operator_construction":
            if "operation" in cfg:
                cfg["operation"] = "qml.PauliRot(t, 'XX', wires=[0, 1])"
            else:
                cfg["rotation_operations"] = "Use native Pauli-axis rotations of each original affine angle."
        elif site == "differentiation_backend":
            cfg["diff_method"] = "backprop"
        return gates.candidate(case, x, cfg)

    if site == "unchanged":
        return gates.candidate(case, x)
    return _algebra(case, np.asarray(x, dtype=float), site)
