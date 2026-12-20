"""A two-qubit derivative witness derived from PennyLane issue 10172."""
from functools import lru_cache
import math

import mpmath as mp
import pennylane as qml
from pennylane import numpy as pnp

GROUP = "controlled-hadamard-fusion"
ISSUE = "https://github.com/PennyLaneAI/pennylane/issues/10172"
SOURCE = {
    "parameters": ["t"], "domains": {"t": [-2 * math.pi, 2 * math.pi]},
    "initial_state": "|00>, wire order [0,1]",
    "gates": ["RY(t) on wire 0", "controlled-H with control 0 and target 1"],
    "observable": "X on wire 0", "contract": "expectation and derivative with respect to real t",
}
SAMPLER_IR = {**SOURCE, "gates": [
    {"op": "RY", "wires": [0], "angle": {"coefficients": {"t": "1"}, "offset_pi": "0", "offset_radians": "0"}},
    {"op": "CH", "wires": [0, 1]},
]}
CANDIDATES = {
    "reported": "PennyLane 0.45.1. Apply RY(t,0), then qml.ctrl(qml.transforms.single_qubit_fusion(block),control=0)(), where block queues qml.H(1). Read expval(X(0)) with default.qubit, Autograd backprop.",
    "control": "PennyLane 0.45.1. Apply RY(t,0), then qml.ctrl(block,control=0)(), where block queues qml.H(1). Read expval(X(0)) with default.qubit, Autograd backprop.",
}


def reference(t):
    return math.sin(t) / math.sqrt(2), math.cos(t) / math.sqrt(2)


def independent(t):
    """Differentiate a dense four-amplitude calculation in 60-digit arithmetic."""
    with mp.workdps(60):
        h = mp.sqrt(mp.mpf("0.5"))
        ch = mp.matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, h, h], [0, 0, h, -h]])
        observable = mp.matrix([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])

        def expectation(x):
            state = ch * mp.matrix([mp.cos(x/2), 0, mp.sin(x/2), 0])
            return (state.H * observable * state)[0]

        x = mp.mpf(t)
        return float(expectation(x)), float(mp.diff(expectation, x))


@lru_cache
def _circuit(variant, targets):
    if variant not in CANDIDATES:
        raise ValueError("Unknown fusion pipeline")

    def block():
        for wire in range(1, targets + 1):
            qml.H(wire)

    inside = qml.transforms.single_qubit_fusion(block) if variant == "reported" else block

    @qml.qnode(qml.device("default.qubit", wires=targets+1), interface="autograd", diff_method="backprop")
    def circuit(angle):
        qml.RY(angle, 0)
        qml.ctrl(inside, control=0)()
        return qml.expval(qml.X(0))

    return circuit


def observe(variant, t, targets=1):
    circuit = _circuit(variant, targets)
    x = pnp.array(t, dtype=float, requires_grad=True)
    return float(circuit(x)), float(qml.grad(circuit)(x))
