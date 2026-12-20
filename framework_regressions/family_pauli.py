"""A two-spin reduction of PennyLane issue 10533, paired with the equivalent Pauli rotation."""
from functools import lru_cache
import math


GROUP = "pauli-exponential"
DOMAIN = [-2 * math.pi, 2 * math.pi]
SOURCE = {
    "n_qubits": 2,
    "initial_state": "00",
    "wire_order": "q0_most_significant",
    "parameters": ["t"],
    "domains": {"t": DOMAIN},
    "gates": ["exp(-i * t * (X on wire 0 tensor X on wire 1) / 2)"],
    "observable": "Z on wire 0 tensor I on wire 1",
    "measurement": "exact scalar expectation with no shots",
}
CANDIDATES = {
    "reported": {"operation": "qml.exp(qml.X(0) @ qml.X(1), coeff=-0.5j * t)",
                 "device": "default.qubit", "shots": None, "interface": "autograd",
                 "differentiation": "qml.grad of the QNode with diff_method='parameter-shift'"},
    "control": {"operation": "qml.PauliRot(t, 'XX', wires=[0, 1])",
                "device": "default.qubit", "shots": None, "interface": "autograd",
                "differentiation": "qml.grad of the QNode with diff_method='parameter-shift'"},
}
VARIANTS = ("reported", "control", "exp_backprop")

# Basis-change both X factors, compute parity, rotate, then uncompute.
SAMPLER_IR = {
    "n_qubits": 2, "initial_state": "zero", "wire_order": "q0_most_significant",
    "parameters": ["t"], "domains": {"t": DOMAIN}, "observable": "ZI",
    "gates": [
        {"op": "H", "wires": [0]}, {"op": "H", "wires": [1]}, {"op": "CX", "wires": [0, 1]},
        {"op": "RZ", "wires": [1], "angle": {"offset_radians": "0", "offset_pi": "0", "coefficients": {"t": "1"}}},
        {"op": "CX", "wires": [0, 1]}, {"op": "H", "wires": [0]}, {"op": "H", "wires": [1]},
    ],
}


def reference(t):
    """The spin populations are cos(t/2)^2 and sin(t/2)^2."""
    return math.cos(t), -math.sin(t)


@lru_cache(maxsize=512)
def independent(t):
    """80-digit general matrix exponential and numerical differentiation of its expectation."""
    from mpmath import mp

    # Clone the context so concurrent numerical checks cannot alter each other's precision.
    ctx = mp.clone()
    ctx.dps = 80
    generator = ctx.matrix([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]])
    observable = ctx.diag([1, 1, -1, -1])
    initial = ctx.matrix([1, 0, 0, 0])

    def expectation(time):
        state = ctx.expm(-ctx.j * time * generator / 2) * initial
        return ctx.re((state.H * observable * state)[0])

    time = ctx.mpf(float(t))
    return float(expectation(time)), float(ctx.diff(expectation, time))


@lru_cache(maxsize=3)
def _qnode(variant):
    import pennylane as qml

    if variant not in VARIANTS:
        raise ValueError(f"Unknown Pauli exponential variant {variant!r}")
    method = "backprop" if variant == "exp_backprop" else "parameter-shift"

    @qml.qnode(qml.device("default.qubit", wires=2, shots=None), interface="autograd", diff_method=method)
    def circuit(t):
        if variant == "control":
            qml.PauliRot(t, "XX", wires=[0, 1])
        else:
            qml.exp(qml.X(0) @ qml.X(1), coeff=-0.5j * t)
        return qml.expval(qml.Z(0))

    return circuit


def observe(variant, t):
    import pennylane as qml
    from pennylane import numpy as pnp

    theta = pnp.array(float(t), requires_grad=True)
    node = _qnode(variant)
    return float(node(theta)), float(qml.grad(node)(theta))
