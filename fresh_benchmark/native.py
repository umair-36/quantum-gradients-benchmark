"""Execute native PennyLane rotations or their operator-exponential equivalents."""
from functools import lru_cache, reduce
import json
import time

import numpy as np
from benchmark_panel import candidates  # Register the local qgc package.
from qgc import engine, evaluation


def blind_input(source, config):
    data = evaluation.blind_input(source, engine.candidate_config())
    exp = config["native"] == "exponential"
    data["candidate"] = {
        "backend":"PennyLane 0.45.1 default.qubit, exact scalar Pauli expectation",
        "rotation_operations": (
            "For each RX, RY, or RZ with a nonzero original-coordinate coefficient use "
            "qml.exp(PauliAxis(wire), coeff=-0.5j * affine_angle). Constant rotations use native gates."
            if exp else "Use qml.RX, qml.RY and qml.RZ on the source affine angles."),
        "other_operations":"Use the source H and CNOT operations in their supplied order.",
        "derivative":"qml.jacobian with respect to the vector of original input coordinates, QNode diff_method='parameter-shift', interface='autograd', shots=None, max_diff=1.",
    }
    data["constraints"]["diff_method"] = "parameter-shift"
    return data


@lru_cache(maxsize=64)
def _qnode(encoded, kind):
    import pennylane as qml
    source = json.loads(encoded)
    ops = []
    pauli = {"X":qml.X, "Y":qml.Y, "Z":qml.Z, "I":qml.Identity}
    gates = {"H":qml.H, "CX":qml.CNOT, "RX":qml.RX, "RY":qml.RY, "RZ":qml.RZ}
    for g in source["gates"]:
        angle = g.get("angle")
        terms = [] if angle is None else [(i,c) for i,c in enumerate(engine._linear(angle,source["parameters"])) if c]
        ops.append((g["op"], g["wires"], terms, engine._bias(angle) if angle else 0.))

    @qml.qnode(qml.device("default.qubit",wires=source["n_qubits"]), interface="autograd",
               diff_method="parameter-shift", max_diff=1)
    def node(theta):
        for label, wires, terms, bias in ops:
            if label in ("H","CX"):
                gates[label](wires=wires)
            else:
                angle = bias + sum(c*theta[i] for i,c in terms)
                if terms and kind == "exponential":
                    qml.exp(pauli[label[-1]](wires[0]), coeff=-0.5j*angle)
                else:
                    gates[label](angle,wires=wires)
        obs = reduce(lambda a,b:a@b,(pauli[s](w) for w,s in enumerate(source["observable"])))
        return qml.expval(obs)
    return node


def check(source, config, point):
    import pennylane as qml
    from pennylane import numpy as pnp
    start = time.perf_counter()
    from .checking import classify
    node = _qnode(json.dumps(source, sort_keys=True), config["native"])
    x = pnp.array([point[p] for p in source["parameters"]], requires_grad=True)
    v, g = float(node(x)), np.asarray(qml.jacobian(node)(x), dtype=float)
    result = classify(source, point, v, g)
    result["runtime_seconds"] = time.perf_counter()-start
    return result
