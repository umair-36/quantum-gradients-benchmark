"""Three local compiler mutations and their matched differentiable counterparts.

The optimizer builds a tape at the supplied parameter assignment. The numerical
backend differentiates this compiled tape while retaining its original affine
inputs. No input or expected derivative from the benchmark is stored here.
"""
from __future__ import annotations

from itertools import combinations
import math
import time

import numpy as np
from benchmark_panel import candidates
from qgc import engine, evaluation


KINDS = ("constant_synthesis", "angle_interning", "basis_control")
MATCH_ATOL = 1e-12
PROVENANCE = {
    "constant_synthesis": {
        "source": "https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.transpiler.passes.SubstitutePi4Rotations",
        "practice": "Replace multiples of pi/4 with discrete Clifford and T gates. This local experiment models the odd-multiple path, where a T or T-dagger is required.",
        "mutation": "The non-Clifford table-lookup path captures a trainable angle as a numerical constant.",
    },
    "angle_interning": {
        "source": "https://mlir.llvm.org/docs/Passes/#-cse",
        "practice": "Reuse equivalent intermediate computations through common subexpression elimination.",
        "mutation": "An angle cache treats two runtime values equivalent modulo a full turn as interchangeable symbolic operands.",
    },
    "basis_control": {
        "source": "https://github.com/Qiskit/qiskit/blob/main/qiskit/transpiler/passes/optimization/hoare_opt.py",
        "practice": "Simplify controlled operations when a precondition establishes the control state.",
        "mutation": "A basis-state test at one binding is used as a precondition for differentiating the rewritten tape in a neighborhood.",
    },
}


def _range(source, row, bias):
    low = high = bias
    for name, coefficient in zip(source["parameters"], row, strict=True):
        a, b = (coefficient*v for v in source["domains"][name])
        low += min(a, b)
        high += max(a, b)
    return low, high


def _intersects_lattice(bounds, offset, period):
    lo, hi = bounds
    return math.ceil((lo-offset-MATCH_ATOL)/period) <= math.floor((hi-offset+MATCH_ATOL)/period)


def eligible(source, kind):
    """Inspect possible algebraic conditions and circuit topology only."""
    gates, params = source["gates"], source["parameters"]
    rotations = [(g["op"], np.array(engine._linear(g["angle"], params)), engine._bias(g["angle"]))
                 for g in gates if "angle" in g]
    if kind == "constant_synthesis":
        return any(np.any(c) and _intersects_lattice(_range(source, c, b), math.pi/4, math.pi/2)
                   for _, c, b in rotations)
    if kind == "angle_interning":
        return any(a==b and np.any(c!=d) and _intersects_lattice(_range(source, c-d, x-y), 0, math.tau)
                   for (a, c, x), (b, d, y) in combinations(rotations, 2))
    if kind == "basis_control":
        # This is a structural overapproximation of dependence. Eligibility
        # alone does not establish that a given observable exposes a mismatch.
        touched = set()
        for g in gates:
            if g["op"] == "CX":
                control, target = g["wires"]
                if control in touched:
                    return True
                if target in touched:
                    touched.add(control)
            elif "angle" in g and any(engine._linear(g["angle"], params)):
                touched.add(g["wires"][0])
        return False
    raise ValueError(f"Unknown local pipeline {kind}")


def choose_config(source, kind, *, control=False):
    if not eligible(source, kind):
        raise ValueError(f"No structural candidate for {kind}")
    return {"kind":kind, "control":control}


def blind_input(source, config):
    """Describe the executed algorithm, including guards, without outcome labels."""
    control, kind = config["control"], config["kind"]
    specification = {
        "constant_synthesis": (
            "For each rotation evaluate its angle a, and let k be the nearest integer to a/(pi/4). "
            "When k is odd and |a-k*pi/4| <= 1e-12, use the fixed rotation k*pi/4 about its original axis. "
            + ("Apply this substitution only to expressions with all original-coordinate coefficients zero. " if control else "")
            + "All other rotations retain their original angle expression."),
        "angle_interning": (
            "Build an operand table in source order, shared across wire indices. For a rotation retain its axis and wire. "
            "Use the first stored operand on the same axis whose numerical angle differs from this angle by an integer "
            "multiple of 2*pi to absolute tolerance 1e-12"
            + (" and whose original-coordinate coefficient vector is identical" if control else "")
            + ". On a match use that earlier operand's entire affine expression. Otherwise store this operand."),
        "basis_control": (
            "Emit each CNOT unchanged." if control else
            "At each CNOT, simulate the original prefix at this input. If the Euclidean norm of the amplitudes with "
            "control bit 1 is at most 1e-12, omit this CNOT. If the norm for control bit 0 is at most 1e-12, emit "
            "an unconditional X on the target. Otherwise emit the CNOT. All rotations retain their original expressions."),
    }
    data = evaluation.blind_input(source, engine.candidate_config())
    data["candidate"] = {"angle_binding":"Use the source affine angle expressions in the given wire and gate order.",
                         "tape_construction":specification[kind],
                         "differentiation":"Build the tape at the supplied point. Backpropagate through the selected "
                         "tape's operands and apply their affine coefficient transpose to return the original-coordinate gradient."}
    return data


def _basis_bit(source, prefix, angles, wire):
    n = source["n_qubits"]
    state = candidates._qnode(n, tuple(prefix), source["observable"], True)(angles)
    bit = 1 << (n-1-wire)
    zero = np.arange(1 << n) & bit == 0
    for value, opposite_sector in ((0, ~zero), (1, zero)):
        norm = float(np.linalg.norm(state[opposite_sector]))
        if norm <= MATCH_ATOL:
            return value, norm
    return None, None


def _control_tangent_effect(source, prefix, angles, coeff, wires, basis):
    """Norm of (CNOT - specialized operation) d|prefix>/dx at this point."""
    # For R(a)=exp(-iaP/2), dR(a)/da = R(a+pi)/2. Shifting just one
    # occurrence gives its state tangent for this exact original assignment.
    active = [idx[0] for _, _, idx in prefix if idx and np.any(coeff[idx[0]])]
    if not active:
        return np.zeros(len(source["parameters"]))
    shifted = np.tile(angles, (len(active),1))
    shifted[np.arange(len(active)),active] += math.pi
    fun = candidates._qnode(source["n_qubits"],tuple(prefix),source["observable"],True)
    tangents = coeff[active].T @ np.asarray(fun(shifted))/2
    n = source["n_qubits"]
    control, target = (1 << (n-1-w) for w in wires)
    indices = np.arange(1 << n)
    opposite = indices[(indices & control != 0) != bool(basis)]
    return np.linalg.norm(tangents[:,opposite] - tangents[:,opposite ^ target], axis=1)


def _compile(source, config, point, trace=None):

    kind, control = config["kind"], config["control"]
    if kind not in KINDS or type(control) is not bool:
        raise ValueError("Unknown local pipeline configuration")
    params = source["parameters"]
    rotations = [g["angle"] for g in source["gates"] if "angle" in g]
    coeff = np.array([engine._linear(e, params) for e in rotations])
    angles = np.array([engine._bias(e) for e in rotations]) + coeff @ [point[p] for p in params]
    ops = candidates._operations(source, "backprop")
    compiled, fixed, table = [], [], []
    gate_positions = [i for i, g in enumerate(source["gates"]) if "angle" in g]

    def fixed_operand(value):
        fixed.append(value)
        return (len(angles)+len(fixed)-1,)

    for j, (op, wires, indices) in enumerate(ops):
        if indices and kind == "constant_synthesis":
            i = indices[0]
            k = round(angles[i]/(math.pi/4))
            snapped = k*(math.pi/4)
            if k % 2 and abs(angles[i]-snapped)<=MATCH_ATOL and (not control or not np.any(coeff[i])):
                # A fixed-axis rotation is the exact expectation-equivalent
                # unitary of the corresponding constant Clifford+T sequence.
                indices = fixed_operand(snapped)
                if trace is not None:
                    trace.append(dict(gate_index=j, op=op, wires=list(wires), bound_angle=float(angles[i]),
                                      k=int(k), constant_angle=float(snapped), guard_distance=float(abs(angles[i]-snapped)),
                                      original_coefficients=coeff[i].tolist(), derivative_operand_changed=bool(np.any(coeff[i]))))
        elif indices and kind == "angle_interning":
            i = indices[0]
            for axis, representative in table:
                if (op == axis and abs(math.remainder(angles[i]-angles[representative], math.tau)) <= MATCH_ATOL
                        and (not control or np.array_equal(coeff[i], coeff[representative]))):
                    indices = (representative,)
                    if trace is not None:
                        difference = angles[i]-angles[representative]
                        trace.append(dict(gate_index=j, op=op, wires=list(wires), bound_angle=float(angles[i]),
                            reused_gate_index=gate_positions[representative], reused_angle=float(angles[representative]),
                            whole_turns=round(difference/math.tau), guard_distance=abs(math.remainder(difference, math.tau)),
                            original_coefficients=coeff[i].tolist(), reused_coefficients=coeff[representative].tolist(),
                            derivative_operand_changed=not np.array_equal(coeff[i], coeff[representative])))
                    break
            else:
                table.append((op, i))
        elif op == "CX" and kind == "basis_control" and not control:
            basis, norm = _basis_bit(source, ops[:j], angles, wires[0])
            if basis is not None and trace is not None:
                effect = _control_tangent_effect(source, ops[:j], angles, coeff, wires, basis)
                trace.append(dict(gate_index=j, op=op, wires=list(wires), bound_control_state=basis,
                                  opposite_sector_norm=norm, local_state_tangent_change_norm=effect.tolist(),
                                  derivative_operand_changed=bool(np.max(effect)>1e-10)))
            if basis == 0:
                continue
            if basis == 1:
                # RX(pi) differs from X only by a circuit-wide phase.
                op, wires, indices = "RX", (wires[1],), fixed_operand(math.pi)
        compiled.append((op, wires, indices))

    return tuple(compiled), [*angles, *fixed], coeff


def branch_trace(source, config, point):
    """Collect the branch choices of the same tape builder used in observe()."""
    trace = []
    _compile(source, config, point, trace)
    return trace


def observe(source, config, point):
    """Execute an actual PennyLane compiled tape, then pull its derivatives back."""
    import pennylane as qml
    from pennylane import numpy as pnp
    compiled, values, coeff = _compile(source, config, point)
    fun = candidates._qnode(source["n_qubits"], compiled, source["observable"], False)
    operands = pnp.array(values, requires_grad=True)
    observed_value = float(fun(operands))
    partials = np.asarray(qml.grad(fun)(operands), dtype=float)
    return observed_value, coeff.T @ partials[:len(coeff)]


def check(source, config, point):
    from .checking import classify
    started = time.perf_counter()
    value, gradient = observe(source, config, point)
    result = classify(source, point, value, gradient)
    result["runtime_seconds"] = time.perf_counter()-started
    return result
