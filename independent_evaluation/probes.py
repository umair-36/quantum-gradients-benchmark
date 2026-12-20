"""Deterministic, pre-execution probes for exact Pauli values and first derivatives.

Inputs are the public row, a salt, and a point budget. No execution results,
private labels, or optimization against the candidate output are used.
"""

from fractions import Fraction
import hashlib
import itertools
import json

import numpy as np


PI = np.pi


def _affine(gate, names):
    """Pack original-coordinate coefficients followed by the constant in radians."""
    angle = gate["angle"]
    coeff = angle["coefficients"]
    return np.array(
        [float(Fraction(coeff.get(n, "0"))) for n in names]
        + [float(Fraction(angle["offset_pi"])) * PI + float(Fraction(angle["offset_radians"]))]
    )


def _levels(form, low, high, step, offset=0.0):
    """All levels offset + k * step of an affine form intersecting the box."""
    coeff = form[:-1]
    left = np.minimum(coeff * low, coeff * high).sum() + form[-1]
    right = np.maximum(coeff * low, coeff * high).sum() + form[-1]
    first = int(np.ceil((left - offset) / step - 1e-12))
    last = int(np.floor((right - offset) / step + 1e-12))
    return [offset + k * step for k in range(first, last + 1)]


def _project(equations, low, high, rng):
    """Intersect affine constraints with the box, retaining unconstrained variation."""
    matrix = np.array([form[:-1] for form, _ in equations])
    rhs = np.array([level - form[-1] for form, level in equations])
    inverse = np.linalg.pinv(matrix)
    for _ in range(12):
        base = rng.uniform(low, high)
        point = base + inverse @ (rhs - matrix @ base)
        if len(equations) == 1 and np.any(matrix):
            # A direct solve also hits exact numeric-zero tests for simple rotations.
            pivot = np.argmax(abs(matrix[0]))
            point[pivot] = 0
            point[pivot] = (rhs[0] - matrix[0] @ point) / matrix[0, pivot]
        if np.all(point >= low - 1e-12) and np.all(point <= high + 1e-12):
            point = np.clip(point, low, high)
            if np.max(abs(matrix @ point - rhs)) < 5e-13:
                return point
    return None


def _control_conditions(gates, names):
    """Polar preparations on CNOT controls, with unbound spectator coordinates."""
    local = {}
    conditions = []
    for gate in gates:
        wire = gate["wires"][0]
        op = gate["op"]
        if op == "CX":
            prefix = local.get(wire, [])
            transverse = [f for axis, f in prefix if axis in ("RX", "RY")]
            if 0 < len(transverse) <= 3:
                for levels in itertools.product((0.0, PI), repeat=len(transverse)):
                    conditions.append(list(zip(transverse, levels)))
            # A quarter-turn about Z aligns two different transverse axes.
            # The two transverse angles can then cancel or sum to a half-turn.
            if len(prefix) == 3:
                (a, first), (b, middle), (c, last) = prefix
                if b == "RZ" and {a, c} == {"RX", "RY"}:
                    for quarter in (-PI / 2, PI / 2):
                        orientation = (1 if a == "RY" else -1) * np.sign(quarter)
                        for level in (0.0, PI, -PI):
                            conditions.append([(middle, quarter), (last - orientation * first, level)])
            for w in gate["wires"]:
                local[w] = []
        elif "angle" in gate:
            local.setdefault(wire, []).append((op, _affine(gate, names)))
        else:
            local[wire] = []
    return conditions


def _strata(row, names, low, high):
    gates = [g for g in row["source"]["gates"] if isinstance(g, dict)]
    forms = []
    for gate in gates:
        if "angle" in gate:
            f = _affine(gate, names)
            if not any(a == gate["op"] and np.array_equal(t, f) for a, t in forms):
                forms.append((gate["op"], f))

    candidate = row["candidate"]
    candidate = candidate if isinstance(candidate, dict) else {}
    construction = candidate.get("tape_construction", "").lower()
    conditions = []
    if "operand table" in construction:
        for (axis, first), (other_axis, second) in itertools.combinations(forms, 2):
            delta = first - second
            if axis == other_axis and np.any(delta[:-1]):
                for level in _levels(delta, low, high, 2 * PI):
                    conditions.append([(delta, level)])
    elif "control bit" in construction:
        conditions = _control_conditions(gates, names)
    elif "odd" in construction and "pi/4" in construction:
        for _, form in forms:
            if np.any(form[:-1]):
                for level in _levels(form, low, high, PI / 2, PI / 4):
                    conditions.append([(form, level)])
    elif "!= 0" in candidate.get("rx_emission", ""):
        conditions = [[(f, 0.0)] for axis, f in forms if axis == "RX" and np.any(f[:-1])]
    directed = bool(conditions)
    if not directed:
        for _, form in forms:
            if np.any(form[:-1]):
                for level in (0.0, PI / 2, -PI / 2, PI):
                    conditions.append([(form, level)])
    return conditions, directed


def points(row, salt="discovery", count=20):
    """Return at most 20 distinct in-domain vectors in declared coordinate order."""
    count = min(20, max(0, int(count)))
    if not count:
        return []
    names = row["coordinates"]["ordered_parameters"]
    bounds = row["source"]["domains"]
    low = np.array([bounds[n][0] for n in names], dtype=float)
    high = np.array([bounds[n][1] for n in names], dtype=float)
    key = json.dumps([str(salt), row["id"]], separators=(",", ":")).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))

    out = []

    def add(point):
        if point is None or len(out) >= count:
            return
        if not any(np.allclose(point, prev, atol=1e-12, rtol=0) for prev in out):
            out.append(point.copy())

    conditions, directed = _strata(row, names, low, high)
    rng.shuffle(conditions)
    add(rng.uniform(low, high))
    add(np.clip(np.zeros(len(low)), low, high))
    add(rng.uniform(low, high))
    # Test one feasible point per surface before spending probes on resampling it.
    target_quota = min(count, 13 if directed else 7)
    for _ in range(2):
        for condition in conditions:
            if len(out) >= target_quota:
                break
            add(_project(condition, low, high, rng))
    add(high)
    add(low)
    for _ in range(2):
        multiples = rng.integers(-4, 5, len(low))
        add(np.clip(multiples * PI / 4, low, high))
    # Independently permuted marginal strata spread the remaining interior probes.
    remaining = count - len(out)
    if remaining and np.any(high > low):
        unit = np.column_stack([
            (rng.permutation(remaining) + rng.random(remaining)) / remaining for _ in low
        ])
        for point in low + unit * (high - low):
            add(point)
    return out
