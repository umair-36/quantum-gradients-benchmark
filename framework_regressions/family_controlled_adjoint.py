"""Controlled adjoint rotation with a first derivative under higher-order parameter-shift.

PennyLane issue 10535 reports the wrapper-sensitive behavior on 0.45.1. This
two-operation reduction isolates coherence between the control branches; it
measures only a first derivative. The matched control changes just max_diff.
"""
from functools import lru_cache
import math


GROUP = "controlled-adjoint-rotation"
ISSUE = "https://github.com/PennyLaneAI/pennylane/issues/10535"
SOURCE = {
    "n_qubits": 2, "initial_state": "|00>", "wire_order": "q0_most_significant",
    "parameters": ["t"], "domains": {"t": [-2 * math.pi, 2 * math.pi]},
    "gates": ["H on wire 0", "controlled RY(-t), control wire 0 and target wire 1"],
    "observable": "X on wire 0 tensor I on wire 1",
    "measurement": "exact scalar expectation and first derivative in t, shots=None",
}
_PIPELINE = {
    "operation": "qml.H(0); qml.ctrl(qml.adjoint(qml.RY(t, wires=1)), control=0)",
    "measurement": "qml.expval(qml.X(0))",
    "device": "default.qubit", "interface": "autograd", "diff_method": "parameter-shift",
    "differentiate": "qml.grad of the scalar QNode with respect to t",
}
CANDIDATES = {
    "reported": {**_PIPELINE, "max_diff": 2},
    "control": {**_PIPELINE, "max_diff": 1},
}
VARIANTS = ("reported", "control", "native_cry", "wrapped_backprop")
SAMPLER_IR = {
    **SOURCE, "initial_state": "zero", "observable": "XI",
    "gates": [
        {"op": "H", "wires": [0]},
        {"op": "RY", "wires": [1], "angle": {"coefficients":{"t":"-1/2"}, "offset_pi":"0", "offset_radians":"0"}},
        {"op": "CX", "wires": [0, 1]},
        {"op": "RY", "wires": [1], "angle": {"coefficients":{"t":"1/2"}, "offset_pi":"0", "offset_radians":"0"}},
        {"op": "CX", "wires": [0, 1]},
    ],
}
SAMPLER_IR.pop("measurement")


def reference(t):
    """The two target states have overlap <0|RY(-t)|0> = cos(t/2)."""
    return math.cos(t/2), -0.5*math.sin(t/2)


@lru_cache(maxsize=1024)
def independent(t):
    """80-digit dense controlled-unitary expectation, differentiated by mpmath."""
    from mpmath import mp
    ctx = mp.clone()
    ctx.dps = 80
    state = ctx.matrix([1, 0, 1, 0]) / ctx.sqrt(2)
    observable = ctx.matrix([[0,0,1,0], [0,0,0,1], [1,0,0,0], [0,1,0,0]])

    def expectation(angle):
        c, s = ctx.cos(angle/2), ctx.sin(angle/2)
        gate = ctx.matrix([[1,0,0,0], [0,1,0,0], [0,0,c,s], [0,0,-s,c]])
        psi = gate * state
        return (psi.H * observable * psi)[0]

    x = ctx.mpf(float(t))
    return float(expectation(x)), float(ctx.diff(expectation,x))


@lru_cache(maxsize=4)
def _qnode(variant):
    import pennylane as qml
    if variant not in VARIANTS:
        raise ValueError("Unknown controlled-rotation pipeline")
    diff = "backprop" if variant == "wrapped_backprop" else "parameter-shift"
    depth = 1 if variant == "control" else 2

    @qml.qnode(qml.device("default.qubit", wires=2, shots=None), interface="autograd",
               diff_method=diff, max_diff=depth)
    def circuit(t):
        qml.H(0)
        if variant == "native_cry":
            qml.CRY(-t, wires=[0,1])
        else:
            qml.ctrl(qml.adjoint(qml.RY(t, wires=1)), control=0)
        return qml.expval(qml.X(0))
    return circuit


def observe(variant, t):
    import pennylane as qml
    from pennylane import numpy as pnp
    x = pnp.array(float(t), requires_grad=True)
    node = _qnode(variant)
    return float(node(x)), float(qml.grad(node)(x))


def _published_witness():
    """Original issue's seeded observable and preparation, checked with dense tangents."""
    import numpy as np
    import pennylane as qml
    from pennylane import numpy as pnp
    t = 1.6812
    coeff = np.random.default_rng(7).normal(size=6)
    h = qml.Hamiltonian(coeff.tolist(), [qml.Z(0),qml.X(1),qml.Y(0) @ qml.Z(1),
                                          qml.X(0),qml.Z(1),qml.Y(1)])

    def circuit(x):
        for w in (0,1):
            qml.RY(0.4133+0.2711*w,wires=w)
            qml.RX(0.2297+0.3119*w,wires=w)
        qml.CNOT([0,1])
        for w in (0,1):
            qml.RZ(0.1721+0.4337*w,wires=w)
        qml.ctrl(qml.adjoint(qml.RY(x,wires=0)),control=1)
        return qml.expval(h)

    x = pnp.array(t, requires_grad=True)
    paths = {}
    for method, depth in (("parameter-shift",2), ("parameter-shift",1), ("backprop",2)):
        node = qml.QNode(circuit, qml.device("default.qubit",wires=2), interface="autograd",
                         diff_method=method, max_diff=depth)
        paths[f"{method}_max_diff_{depth}"] = [float(node(x)),float(qml.grad(node)(x))]

    eye = np.eye(2)
    X = np.array([[0,1],[1,0]])
    Y = np.array([[0,-1j],[1j,0]])
    Z = np.diag([1,-1])
    def rotation(pauli, a):
        return math.cos(a/2)*eye - 1j*math.sin(a/2)*pauli

    state = np.kron(*[rotation(X,.2297+.3119*w) @ rotation(Y,.4133+.2711*w) @ [1,0] for w in (0,1)])
    state = np.kron(rotation(Z,.1721),rotation(Z,.1721+.4337)) @ state[[0,1,3,2]]
    p0, p1 = np.diag([1,0]), np.diag([0,1])
    inverse_ry = rotation(Y,-t)
    psi = (np.kron(eye,p0)+np.kron(inverse_ry,p1)) @ state
    tangent = np.kron(.5j*Y @ inverse_ry,p1) @ state
    obs = sum(a*np.kron(left,right) for a,(left,right) in zip(coeff,
              [(Z,eye),(eye,X),(Y,Z),(X,eye),(eye,Z),(eye,Y)],strict=True))
    expected = [float(np.vdot(psi,obs @ psi).real), float(2*np.vdot(tangent,obs @ psi).real)]
    assert all(abs(v[0]-expected[0])<1e-11 for v in paths.values())
    assert abs(paths["parameter-shift_max_diff_2"][1]-expected[1])>1e-2
    assert all(abs(v[1]-expected[1])<1e-10 for k,v in paths.items() if k!="parameter-shift_max_diff_2")
    return {"t":t,"reference":expected,"observed":paths}


def diagnostics():
    from importlib.metadata import version
    rows = []
    for t in (0.,1e-6,.7,-.7,math.pi,2*math.pi):
        truth = reference(t)
        mp_truth = independent(t)
        checks = {v:observe(v,t) for v in VARIANTS}
        assert max(abs(a-b) for a,b in zip(truth,mp_truth))<1e-13
        assert all(abs(value-truth[0])<1e-11 for value,_ in checks.values())
        assert all(abs(checks[v][1]-truth[1])<1e-10 for v in VARIANTS if v!="reported")
        rows.append({"t":t, "reference":truth, "dense_80_digit":mp_truth, "pipelines":checks})
    assert abs(rows[2]["pipelines"]["reported"][1]-rows[2]["reference"][1])>0.07
    return {"issue":ISSUE,"pennylane_version":version("pennylane"),"published_circuit":_published_witness(),
            "reduction":rows}


if __name__ == "__main__":
    import json
    from pathlib import Path
    dest = Path(__file__).parent / "output" / "controlled_adjoint_diagnostics.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(diagnostics(),indent=2)+"\n",encoding="utf-8")
    print(dest)
