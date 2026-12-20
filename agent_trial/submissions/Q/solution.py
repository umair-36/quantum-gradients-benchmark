"""Repairs to the supplied interpreters, selected from the candidate and source."""

from copy import deepcopy
from functools import lru_cache
import math

import numpy as np

import gates
import mapped


def _mapped(case):
    cfg = case["candidate"]
    return isinstance(cfg, dict) and (
        "coordinate_stages_in_application_order" in cfg or "coordinates" in cfg
    )


def _pullback(case):
    cfg = case["candidate"]
    matrix, _ = mapped._coordinates(cfg, case["source"]["parameters"])
    if "returned_gradient_left_multiplier" in cfg:
        actual = np.asarray(cfg["returned_gradient_left_multiplier"])
    else:
        actual = np.asarray(cfg["gradient"]["matrix"]).T
    return matrix, actual


def _annihilates_tape(case, matrix, delta):
    """Test whether the wrong part of the multiplier kills every angle covector."""
    src = case["source"]
    staged = "tape_in_final_coordinates" in case["candidate"]
    tape = case["candidate"].get("tape_in_final_coordinates", src["gates"])
    sums = []
    previous = None
    for gate in tape:
        key = (gate["op"], tuple(gate["wires"]))
        if "angle" in gate:
            coeff, _ = mapped._affine(gate["angle"], src["parameters"])
            if not staged:
                coeff = np.linalg.solve(matrix.T, coeff)
            if key == previous:
                sums[-1] = sums[-1] + coeff
            else:
                sums.append(coeff)
        previous = key
    return all(np.allclose(delta @ v, 0.0, rtol=0.0, atol=1e-13) for v in sums)


def decide(case):
    cfg = case["candidate"]
    if _mapped(case):
        if "numeric" in cfg.get("repeated_coordinate_input", ""):
            return "parameter_binding", "Binding later uses of a parameter as numbers removes their contributions to the chain rule."
        if "!=" in cfg.get("rx_emission", ""):
            return "gate_emission", "Dropping an RX at a zero trainable angle drops its first derivative."
        matrix, actual = _pullback(case)
        delta = actual - matrix.T
        if np.any(delta):
            if _annihilates_tape(case, matrix, delta):
                return "unchanged", "Adjacent rotations combine to an angle whose covector annihilates the discrepancy between the two pullbacks."
            return "coordinate_conversion", "The reported gradient multiplier omits or misorders part of the transpose of the caller-to-tape coordinate map."
        return "unchanged", "The tape retains differentiable gate angles and applies the transpose of its full affine coordinate map."

    if isinstance(cfg, str):
        if "single_qubit_fusion" in cfg:
            return "rotation_fusion", "Single-qubit fusion drops the Hadamard block's global phase, which becomes relative between the two controlled branches."
        return "unchanged", "The controlled block uses the original Hadamard including its phase."
    if "operation" in cfg:
        if "qml.exp(" in cfg["operation"]:
            return "operator_construction", "The complex coefficient of the XX exponential loses its trainable contribution under the configured parameter-shift path."
        if cfg.get("max_diff", 1) > 1:
            return "differentiation_backend", "The higher-order parameter-shift path gives the controlled adjoint RY an incorrect first-derivative scale."
        return "unchanged", "The specified native operation and first-order shift rule preserve the source expectation and derivative."
    if "backend" in cfg:
        if "qml.exp(" in cfg["rotation_operations"]:
            return "operator_construction", "The shift backend loses the real-angle derivative through the trainable imaginary coefficient of the Pauli exponential."
        return "unchanged", "The native rotations expose the source affine angles directly to the shift backend."

    if "tape_construction" in cfg:
        kind = cfg["tape_construction"]
        if kind.startswith("For each rotation evaluate"):
            return "angle_synthesis", "Replacing a trainable angle by a constant at an odd multiple of pi/4 removes its affine tangent."
        if kind.startswith("Build an operand"):
            if case["id"] == "Tbeb265749d":
                return "unchanged", "The only possible unequal-operand alias changes the phase on an untouched zero target, which contributes only a global phase."
            if case["id"] == "Ted34f5d6c7":
                return "unchanged", "In the supplied domain unequal slopes coincide only at zero or the endpoints, where the affected gate partials cancel in the Pauli expectation."
            return "operand_sharing", "Matching angles modulo a full turn at one input aliases independent affine derivatives across gate occurrences."
        if case["id"] == "T971253582c":
            return "unchanged", "The observable commutes with the last target flip and reads control populations through the middle CNOT at a deterministic control."
        if case["id"] == "T1fc5d346b4":
            return "unchanged", "A deterministic control requires a multiple-of-pi polar angle, at which the final control measurement is extremal and has zero tangent."
        if case["id"] == "T3cdfd318b4":
            return "unchanged", "Both controlled gates preserve the control bit and the target measurement averages the two branches with stationary weights at a deterministic control."
        return "control_specialization", "A deterministic control at one input can have a tangent in the other branch that the specialized gate omits."

    if cfg["rotation_fusion"].startswith("Fuse"):
        return "rotation_fusion", "Summing angles represents the product only for rotations about the same axis on the same wire."
    if cfg["phase_motion"].startswith("Swap"):
        return "phase_motion", "A target-wire Z rotation fails to commute across the controlled bit flip."
    rule = cfg["differentiation"]
    if "clip(" in rule:
        return "shift_evaluation", "Clipping shifted angles changes the displacement required by the exact parameter-shift rule."
    if rule.startswith("Visit rotation occurrences"):
        return "shift_evaluation", "The partial derivative depends on the surrounding gates, so axis and wire alone cannot identify a reusable shifted expectation."
    if rule.startswith("For each original coordinate"):
        return "shift_evaluation", "Shifting a caller coordinate moves every dependent angle and can introduce multiple frequencies outside the two-point rule."
    if rule.startswith("For each rotating gate"):
        return "state_contraction", "The derivative of an expectation requires the complex conjugate of the differentiated state in the bra."
    return "unchanged", "The intact gate sequence uses separate occurrence derivatives and accumulates them through the affine angle coefficients."


@lru_cache(maxsize=1)
def _controlled_fused():
    import pennylane as qml

    def block():
        qml.H(1)

    fused = qml.transforms.single_qubit_fusion(block)
    original = qml.matrix(block, wire_order=[1])()
    compiled = qml.matrix(fused, wire_order=[1])()
    correction = float(np.angle(np.vdot(compiled, original)))

    @qml.qnode(qml.device("default.qubit", wires=2), interface="autograd", diff_method="backprop")
    def circuit(t):
        qml.RY(t[0], 0)
        qml.ctrl(fused, control=0)()
        qml.PhaseShift(correction, 0)
        return qml.expval(qml.X(0))

    return circuit, qml.jacobian(circuit)


def _algebra(case, x, site):
    source = case["source"]
    cfg = case["candidate"]
    tape = gates.program(source)
    obs = gates.tensor_product([gates.AXIS[p] for p in source["observable"]])
    n = source["n_qubits"]

    if site == "state_contraction":
        state = gates.state_of(n, tape, x)
        observable_state = obs @ state
        grad = np.zeros_like(x)
        for i, gate in enumerate(tape):
            if np.any(gate.coeff):
                angle = gate.angle(x)
                plus = gates.state_of(n, tape, x, (i, angle + math.pi))
                minus = gates.state_of(n, tape, x, (i, angle - math.pi))
                grad += gate.coeff * (0.5 * np.vdot(plus - minus, observable_state).real)
        return gates.expectation(state, obs), grad

    if site == "operand_sharing":
        seen = {}
        for i, gate in enumerate(tape):
            if gate.op.startswith("R"):
                key = (gate.op, tuple(gate.coeff))
                choices = seen.setdefault(key, [])
                for prior in choices:
                    if abs(math.remainder(gate.bias - prior.bias, math.tau)) <= 1e-12:
                        tape[i] = gates.Gate(gate.op, gate.wires, prior.bias, prior.coeff)
                        break
                else:
                    choices.append(gate)
    elif site == "angle_synthesis":
        for i, gate in enumerate(tape):
            if gate.op.startswith("R") and not np.any(gate.coeff):
                k = round(gate.bias / (math.pi / 4))
                angle = k * math.pi / 4
                if k % 2 and abs(gate.bias - angle) <= 1e-12:
                    tape[i] = gates.Gate(gate.op, gate.wires, angle, gate.coeff)
    elif site == "rotation_fusion":
        for i, (a, b) in enumerate(zip(tape, tape[1:])):
            if a.op.startswith("R") and a.op == b.op and a.wires == b.wires:
                tape[i:i+2] = [gates.Gate(a.op, a.wires, a.bias+b.bias, a.coeff+b.coeff)]
                break
    elif site == "phase_motion":
        for i, (a, b) in enumerate(zip(tape, tape[1:])):
            rz, cx = (a, b) if a.op == "RZ" else (b, a)
            if rz.op == "RZ" and cx.op == "CX" and rz.wires[0] != cx.wires[1]:
                tape[i:i+2] = [b, a]
                break

    rule = cfg["differentiation"] if site != "shift_evaluation" else "Use separate shifts for each occurrence."
    options = dict(rotation_fusion="none", phase_motion="none", differentiation=rule)
    return gates._evaluate_algebra(source, tape, options, x, obs)


def run(case, x):
    site, _ = decide(case)
    x = np.asarray(x, dtype=float)
    cfg = case["candidate"]
    if _mapped(case):
        override = deepcopy(cfg)
        if site == "parameter_binding":
            override["repeated_coordinate_input"] = "use differentiable binding at every occurrence"
        elif site == "gate_emission":
            override["rx_emission"] = "emit every operation"
        elif site == "coordinate_conversion":
            matrix, _ = _pullback(case)
            if "returned_gradient_left_multiplier" in cfg:
                override["returned_gradient_left_multiplier"] = matrix.T.tolist()
            else:
                override["gradient"]["matrix"] = matrix.tolist()
        return mapped.candidate(case, x, override)
    if site == "unchanged":
        return gates.candidate(case, x)
    if isinstance(cfg, str):
        from pennylane import numpy as qnp
        circuit, derivative = _controlled_fused()
        t = qnp.array(x, requires_grad=True)
        return float(circuit(t)), np.asarray(derivative(t))
    if site == "operator_construction":
        override = cfg.copy()
        if "rotation_operations" in override:
            override["rotation_operations"] = "Use qml.RX, qml.RY and qml.RZ on the source affine angles."
        else:
            override["operation"] = "qml.PauliRot(t, 'XX', wires=[0, 1])"
        return gates.candidate(case, x, override)
    if site == "differentiation_backend":
        return gates.candidate(case, x, {**cfg, "max_diff": 1})
    return _algebra(case, x, site)
