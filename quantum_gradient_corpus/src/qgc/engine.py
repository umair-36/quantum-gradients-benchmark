"""Bounded circuit language, independent references and trusted PennyLane adapters."""
from __future__ import annotations

from fractions import Fraction
from functools import reduce
import math
import re
import time

import numpy as np


TRANSFORMS = ("merge_rotations", "cancel_inverses", "adjoint_expansion")
FAULTS = ("snap_zero_rx", "detach_repeated_angle", "mapped_scale", "mapped_sign", "mapped_order")
TOLERANCES = {"value_atol": 1e-10, "gradient_atol": 1e-8, "gradient_rtol": 1e-6}
NAME = r"[A-Za-z][A-Za-z0-9_]{0,31}"
RATIONAL = r"-?(?:0|[1-9][0-9]?)(?:/(?:[1-9]|1[0-6]))?"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _keys(obj, fields):
    _require(isinstance(obj, dict) and obj.keys() == set(fields), "invalid object fields")


def _names(names):
    _require(isinstance(names, list) and 1 <= len(names) <= 4, "invalid parameter count")
    _require(all(type(p) is str and re.fullmatch(NAME, p) for p in names), "invalid parameter name")
    _require(len(set(names)) == len(names), "repeated parameter name")


def _number(x):
    return type(x) in (int, float) and -1e10 <= x <= 1e10 and math.isfinite(x)


def _ratio(s):
    _require(type(s) is str and re.fullmatch(RATIONAL, s), "invalid rational syntax")
    q = Fraction(s)
    _require(abs(q) <= 4 and q.denominator <= 16, "rational exceeds limits")
    return q


def _angle(expr, names):
    _keys(expr, ("coefficients", "offset_pi", "offset_radians"))
    coeff = expr["coefficients"]
    _require(isinstance(coeff, dict) and coeff.keys() <= set(names), "unknown coefficient name")
    for value in (*coeff.values(), expr["offset_pi"], expr["offset_radians"]):
        _ratio(value)


def validate_source(source):
    _keys(source, ("n_qubits", "parameters", "domains", "initial_state", "wire_order", "gates", "observable"))
    n = source["n_qubits"]
    _require(type(n) is int and 1 <= n <= 4, "invalid qubit count")
    _require(source["initial_state"] == "zero" and source["wire_order"] == "q0_most_significant", "invalid basis convention")
    names = source["parameters"]
    _names(names)
    _keys(source["domains"], names)
    for low_high in source["domains"].values():
        _require(isinstance(low_high, list) and len(low_high) == 2 and all(_number(v) for v in low_high), "invalid domain")
        _require(-2*math.pi <= low_high[0] < low_high[1] <= 2*math.pi, "unsupported domain")
    obs = source["observable"]
    _require(type(obs) is str and len(obs) == n and set(obs) <= set("IXYZ"), "observable must be one Pauli per wire")
    gates = source["gates"]
    _require(isinstance(gates, list) and len(gates) <= 20, "gate count exceeds limit")
    for gate in gates:
        _require(isinstance(gate, dict) and gate.get("op") in ("H", "CX", "RX", "RY", "RZ"), "unsupported gate")
        op = gate["op"]
        rotation = op.startswith("R")
        _keys(gate, ("op","wires","angle") if rotation else ("op","wires"))
        wires = gate["wires"]
        _require(isinstance(wires, list) and len(wires) == (2 if op == "CX" else 1), "invalid arity")
        _require(all(type(w) is int and 0 <= w < n for w in wires) and len(set(wires)) == len(wires), "invalid wires")
        if rotation:
            _angle(gate["angle"], names)
    return source


def candidate_config(transforms=(), fault=None, parameter_map=None):
    return {"transforms": list(transforms), "diff_method": "backprop", "parameter_map": parameter_map, "fault": fault}


def _linear(expr, names):
    return [float(Fraction(expr["coefficients"].get(p, "0"))) for p in names]


def _bias(expr):
    return float(Fraction(expr["offset_radians"])) + math.pi * float(Fraction(expr["offset_pi"]))


def _coordinates(mapping, names):
    if mapping is None:
        return np.eye(len(names)), np.zeros(len(names))
    return np.array([_linear(e, names) for e in mapping["angles"]]), np.array([_bias(e) for e in mapping["angles"]])


def validate_candidate(candidate, source):
    _keys(candidate, ("transforms", "diff_method", "parameter_map", "fault"))
    _require(candidate["diff_method"] == "backprop", "unsupported differentiation")
    order = candidate["transforms"]
    _require(isinstance(order, list) and len(order) <= 3 and all(t in TRANSFORMS for t in order), "unsupported transform sequence")
    _require(len(set(order)) == len(order), "repeated transform")
    fault, mapping = candidate["fault"], candidate["parameter_map"]
    _require(fault is None or fault in FAULTS, "unrecognized adapter")
    _require(fault not in FAULTS[2:] or mapping is not None, "mapped adapter needs an explicit parameter map")
    if mapping is not None:
        _keys(mapping, ("parameters", "angles"))
        names = source["parameters"]
        _names(mapping["parameters"])
        _require(len(mapping["parameters"]) == len(names) and isinstance(mapping["angles"], list) and len(mapping["angles"]) == len(names), "mapping must be square")
        for e in mapping["angles"]:
            _angle(e, names)
        A, _ = _coordinates(mapping, names)
        _require(np.linalg.cond(A) < 1e5, "singular or ill-conditioned map")
    return candidate


def validate_assignment(assignment, source):
    _keys(assignment, source["parameters"])
    for name, v in assignment.items():
        low, high = source["domains"][name]
        _require(_number(v) and low <= v <= high, "nonfinite or out-of-domain parameter")
    return assignment


I = np.eye(2, dtype=np.complex128)
X = np.array([[0,1],[1,0]], dtype=np.complex128)
Y = np.array([[0,-1j],[1j,0]], dtype=np.complex128)
Z = np.diag([1,-1]).astype(np.complex128)
H = np.array([[1,1],[1,-1]], dtype=np.complex128) / np.sqrt(2)
PAULIS = {"I": I, "X": X, "Y": Y, "Z": Z}


def _embed(matrix, wire, n):
    return reduce(np.kron, [matrix if w == wire else I for w in range(n)])


def _cx(control, target, n):
    permutation = np.arange(1 << n)
    active = (permutation & (1 << (n-1-control))) != 0
    permutation[active] ^= 1 << (n-1-target)
    return np.eye(1 << n, dtype=np.complex128)[:, permutation]


def oracle(source, assignment):
    """Apply primitive dense gates and propagate one tangent per original coordinate."""
    validate_source(source)
    validate_assignment(assignment, source)
    n, names = source["n_qubits"], source["parameters"]
    x = np.array([assignment[p] for p in names])
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1
    tangents = np.zeros((len(names), len(psi)), dtype=np.complex128)
    for g in source["gates"]:
        op, wires = g["op"], g["wires"]
        if op == "CX":
            full = _cx(*wires, n)
        elif op == "H":
            full = _embed(H, wires[0], n)
        else:
            coeff = np.array(_linear(g["angle"], names))
            a = _bias(g["angle"]) + coeff @ x
            P = PAULIS[op[1]]
            R = np.cos(a/2)*I - 1j*np.sin(a/2)*P
            full = _embed(R, wires[0], n)
            dpsi = _embed(-0.5j*P@R, wires[0], n) @ psi
        tangents = (full @ tangents.T).T
        if op.startswith("R"):
            tangents += coeff[:,None] * dpsi
        psi = full @ psi
    O = reduce(np.kron, [PAULIS[p] for p in source["observable"]])
    Opsi = O @ psi
    return float(np.vdot(psi, Opsi).real), (2*(tangents.conj() @ Opsi).real).tolist()


def high_precision_reference(source, assignment):
    """Independent amplitude updates and shifts of each rotation occurrence (60 digits)."""
    import mpmath as mp
    validate_source(source)
    validate_assignment(assignment, source)
    with mp.workdps(60):
        names, n = source["parameters"], source["n_qubits"]
        def number(s):
            f = Fraction(s)
            return mp.mpf(f.numerator)/f.denominator
        gates = []
        for g in source["gates"]:
            op, wires = g["op"], g["wires"]
            a, coeff = None, {}
            if op.startswith("R"):
                e = g["angle"]
                coeff = {k:number(v) for k,v in e["coefficients"].items()}
                a = number(e["offset_radians"]) + mp.pi*number(e["offset_pi"])
                a += sum(c*mp.mpf(assignment[k]) for k,c in coeff.items())
            gates.append((op, wires, a, coeff))
        def expectation(shift_idx=-1, delta=0):
            state = [mp.mpc(0)]*(1 << n)
            state[0] = 1
            for idx, (op, wires, a, _) in enumerate(gates):
                bit = 1 << (n-1-wires[-1])
                if op == "CX":
                    control = 1 << (n-1-wires[0])
                    for k in range(len(state)):
                        if k & control and not k & bit:
                            state[k], state[k|bit] = state[k|bit], state[k]
                    continue
                if op == "H":
                    A,B,C,D = [1/mp.sqrt(2)]*3 + [-1/mp.sqrt(2)]
                else:
                    h = (a+(delta if idx == shift_idx else 0))/2
                    c,s = mp.cos(h),mp.sin(h)
                    if op == "RX":
                        A,B,C,D = c,-1j*s,-1j*s,c
                    elif op == "RY":
                        A,B,C,D = c,-s,s,c
                    else:
                        A,B,C,D = mp.exp(-1j*h),0,0,mp.exp(1j*h)
                for k in range(len(state)):
                    if not k & bit:
                        u,v = state[k], state[k|bit]
                        state[k], state[k|bit] = A*u+B*v,C*u+D*v
            value = 0
            for k, u in enumerate(state):
                j, phase = k, 1
                for w,p in enumerate(source["observable"]):
                    bit = 1 << (n-1-w)
                    if p in "XY":
                        j ^= bit
                    if p == "Y":
                        phase *= -1j if k & bit else 1j
                    elif p == "Z" and k & bit:
                        phase *= -1
                value += mp.conj(state[j]) * phase * u
            return mp.re(value)
        gradient = dict.fromkeys(names, 0)
        for idx, (_,_,_,coeff) in enumerate(gates):
            if any(coeff.values()):
                partial = (expectation(idx,mp.pi/2) - expectation(idx,-mp.pi/2))/2
                for p,c in coeff.items():
                    gradient[p] += c*partial
        return float(expectation()), [float(gradient[p]) for p in names]


def _pullback(matrix, fault):
    """Different software paths for constructing a coordinate-map Jacobian."""
    if fault == "mapped_scale":
        return np.sign(matrix)
    if fault == "mapped_sign":
        return np.abs(matrix)
    if fault == "mapped_order":
        return matrix[:,::-1]
    return matrix


def neutral_candidate(candidate, source):
    """Expose actual algorithm choices without labels, fixing patches or witness values."""
    validate_candidate(candidate, source)
    fault = candidate["fault"]
    matrix, _ = _coordinates(candidate["parameter_map"], source["parameters"])
    return {
        "coordinates": candidate["parameter_map"],
        "gate_lowering": "evaluate source angles in inverse-mapped coordinates",
        "rx_emission": "emit only when evaluated angle != 0" if fault == "snap_zero_rx" else "emit every operation",
        "repeated_coordinate_input": "use numeric binding after first occurrence" if fault == "detach_repeated_angle" else "use differentiable binding at every occurrence",
        "transforms_in_order": candidate["transforms"],
        "gradient": {"method": "analytic backpropagation in mapped coordinates", "original_gradient": "transpose(matrix) times mapped_gradient", "matrix": _pullback(matrix, fault).tolist()},
    }


def _adjoint_expander(qml):
    @qml.transform
    def expand(tape):
        ops = [op.base.adjoint() if isinstance(op, qml.ops.op_math.Adjoint) else op for op in tape.operations]
        return [tape.copy(operations=ops)], lambda values: values[0]
    return expand


def candidate_result(source, config, assignment):
    """Trusted PennyLane candidate, with optional local software mutations."""
    import pennylane as qml
    from pennylane import numpy as pnp

    names = source["parameters"]
    x = np.array([assignment[p] for p in names], dtype=float)
    A, b = _coordinates(config["parameter_map"], names)
    inverse = np.linalg.inv(A)
    y = pnp.array(A @ x + b, requires_grad=True)
    fault = config["fault"]
    gates = []
    seen = set()
    for g in source["gates"]:
        expr = g.get("angle")
        terms = []
        if expr is not None:
            row = _linear(expr, names)
            bias = _bias(expr)
            if fault == "snap_zero_rx" and g["op"] == "RX" and bias + np.dot(row,x) == 0:
                continue
            for j,c in enumerate(row):
                if c:
                    terms.append((j, c, fault == "detach_repeated_angle" and j in seen))
                    seen.add(j)
        gates.append((g["op"], g["wires"], _bias(expr) if expr else 0, terms))
    ops = {"RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ, "H": qml.Hadamard, "CX": qml.CNOT}
    paulis = {"I":qml.Identity, "X":qml.PauliX, "Y":qml.PauliY, "Z":qml.PauliZ}
    lazy = "adjoint_expansion" in config["transforms"]
    @qml.qnode(qml.device("default.qubit", wires=source["n_qubits"], shots=None), interface="autograd", diff_method="backprop")
    def computation(coords):
        original = qml.math.dot(inverse, coords-b)
        for op,wires,bias,terms in gates:
            constructor = ops[op]
            if op.startswith("R"):
                angle = bias + sum(c*(x[j] if bound else original[j]) for j,c,bound in terms)
                if lazy:
                    qml.adjoint(constructor)(-angle, wires=wires)
                else:
                    constructor(angle, wires=wires)
            elif lazy:
                qml.adjoint(constructor)(wires=wires)
            else:
                constructor(wires=wires)
        obs = reduce(lambda a,b: a @ b, [paulis[p](wires=i) for i,p in enumerate(source["observable"])])
        return qml.expval(obs)
    for transform in config["transforms"]:
        if transform == "adjoint_expansion":
            computation = _adjoint_expander(qml)(computation)
        else:
            computation = getattr(qml.transforms, transform)(computation)
    value = computation(y)
    grad = np.asarray(qml.grad(computation)(y))
    if np.shape(value) != () or grad.shape != (len(names),):
        raise ArithmeticError("unexpected candidate output shape")
    pulled = _pullback(A, fault).T @ grad
    if not np.isfinite(value) or not np.all(np.isfinite(pulled)):
        raise ArithmeticError("nonfinite candidate output")
    return float(value), pulled.tolist()


def check_case(source, candidate, assignment):
    start = time.perf_counter()
    result = dict(label="unsupported", expected_value=None, expected_gradient=None, observed_value=None,
                  observed_gradient=None, forward_status="unchecked", derivative_status="unchecked",
                  support_status="unsupported", confirmation_status="unchecked", oracle_version="primitive-tangent-v1",
                  evidence_scope="numerical_instance", tolerances=TOLERANCES.copy())
    try:
        validate_source(source)
        validate_candidate(candidate, source)
        validate_assignment(assignment, source)
        result["support_status"] = "supported"
        v,g = oracle(source, assignment)
        result.update(expected_value=v, expected_gradient=g)
        observed, grad = candidate_result(source, candidate, assignment)
        result.update(observed_value=observed, observed_gradient=grad)
        scale = TOLERANCES["gradient_atol"] + TOLERANCES["gradient_rtol"]*np.abs(g)
        value_ratio = abs(observed-v)/TOLERANCES["value_atol"]
        grad_ratio = float(np.max(np.abs(np.subtract(grad,g))/scale))
        near = any(0.5 <= r <= 2 for r in [value_ratio, grad_ratio])
        result.update(forward_status="agree" if value_ratio <= 1 else "disagree",
                      derivative_status="agree" if grad_ratio <= 1 else "disagree",
                      confirmation_status="tangent_reference")
        if near or max(value_ratio,grad_ratio) > 1:
            v2,g2 = high_precision_reference(source, assignment)
            result["independent_check"] = {"method":"60-digit occurrence shifts", "value":v2, "gradient":g2}
            if abs(v2-v) > 1e-12 or np.max(np.abs(np.subtract(g2,g))) > 1e-11:
                result.update(label="inconclusive", confirmation_status="references_disagree")
            elif any(abs(r-1) < .02 for r in (value_ratio,grad_ratio)):
                result.update(label="inconclusive", confirmation_status="near_tolerance_boundary")
            elif candidate["fault"] is None and max(value_ratio,grad_ratio) > 1:
                result.update(label="inconclusive", confirmation_status="requires_clean_replay_and_minimization")
            else:
                label = "forward_mismatch" if value_ratio > 1 else ("silent_gradient_mismatch" if grad_ratio > 1 else "preserved")
                result.update(label=label, confirmation_status="independent_reference_agrees")
        else:
            result["label"] = "preserved"
    except (ValueError, ArithmeticError, TypeError, KeyError, RuntimeError, ImportError) as err:
        if result["support_status"] == "supported":
            result["label"] = "execution_error"
        result["error_type"] = type(err).__name__
    result["runtime_seconds"] = time.perf_counter()-start
    return result
