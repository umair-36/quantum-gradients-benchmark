from copy import deepcopy
from fractions import Fraction
from functools import lru_cache, reduce
import json
import operator

import numpy as np


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _real(s):
    return float(Fraction(str(s)))


def _affine(expr, names):
    vec = np.asarray([_real(expr["coefficients"].get(p, 0)) for p in names])
    return vec, _real(expr["offset_radians"]) + np.pi*_real(expr["offset_pi"])


def _coordinates(c,names):
    m=np.eye(len(names))
    b=np.zeros(len(names))
    if "coordinate_stages_in_application_order" in c:
        for stage in c["coordinate_stages_in_application_order"]:
            a=np.array([[_real(x) for x in r] for r in stage["matrix"]])
            t=np.pi*np.array([_real(x) for x in stage["offset_pi"]])
            m,b=a@m, a@b+t
    elif c["coordinates"] is not None:
        rows=[_affine(a,names) for a in c["coordinates"]["angles"]]
        m=np.asarray([v for v,_ in rows])
        b=np.asarray([s for _,s in rows])
    return m,b


@lru_cache(maxsize=1024)
def _candidate(source_key,candidate_key):
    import pennylane as qml
    src,c=json.loads(source_key),json.loads(candidate_key)
    n,names=src["n_qubits"],src["parameters"]
    matrix,bias=_coordinates(c,names)
    staged="coordinate_stages_in_application_order" in c
    if staged:
        gates=c["tape_in_final_coordinates"]
        transforms=c["tape_transforms_in_order"]
        returned=np.asarray(c["returned_gradient_left_multiplier"])
        numeric_repeats=skip_zero_rx=False
    else:
        gates=src["gates"]
        transforms=c["transforms_in_order"]
        returned=np.asarray(c["gradient"]["matrix"]).T
        repeat=c["repeated_coordinate_input"]
        if repeat not in {"use numeric binding after first occurrence","use differentiable binding at every occurrence"}:
            raise ValueError("unrecognized binding behavior")
        emit=c["rx_emission"]
        if emit not in {"emit every operation","emit only when evaluated angle != 0"}:
            raise ValueError("unrecognized emission behavior")
        numeric_repeats=repeat=="use numeric binding after first occurrence"
        skip_zero_rx=emit=="emit only when evaluated angle != 0"
    inverse=np.linalg.inv(matrix)
    instructions=[]
    for g in gates:
        affine=_affine(g["angle"],names) if "angle" in g else None
        instructions.append((g["op"],g["wires"],affine))
    ops={"H":qml.Hadamard,"CX":qml.CNOT,"RY":qml.RY,"RX":qml.RX,"RZ":qml.RZ}
    paulis={"I":qml.Identity,"X":qml.X,"Y":qml.Y,"Z":qml.Z}
    @qml.qnode(qml.device("default.qubit",wires=n,shots=None),interface="autograd",diff_method="backprop")
    def tape(coords, untraced):
        local=coords if staged else qml.math.dot(inverse,coords-bias)
        seen=np.zeros(len(names),bool)
        for op,wires,affine in instructions:
            if affine is None:
                ops[op](wires=wires)
                continue
            vec,offset=affine
            if skip_zero_rx and op=="RX" and offset+vec@untraced==0:
                continue
            if numeric_repeats:
                active=np.where(seen,0.,vec)
                detached=vec-active
                angle=offset+qml.math.dot(active,local)+detached@untraced
                seen |= vec!=0
            else:
                angle=offset+qml.math.dot(vec,local)
            ops[op](angle,wires=wires)
        obs=reduce(operator.matmul,[paulis[p](wires=i) for i,p in enumerate(src["observable"])])
        return qml.expval(obs)
    for t in transforms:
        if t in ("cancel_inverses","merge_rotations"):
            tape=getattr(qml.transforms,t)(tape)
        elif t!="adjoint_expansion":
            raise ValueError("unrecognized tape transform")
        # The input grammar supplies primitive rotations, H and CX directly.
        # They contain no adjoint wrappers to expand.
    return tape,qml.grad(tape,argnums=0),matrix,bias,returned


def candidate(row,x,override=None):
    from pennylane import numpy as qnp
    c=row["candidate"] if override is None else override
    tape,grad,m,b,returned=_candidate(_key(row["source"]),_key(c))
    x=np.asarray(x,dtype=float)
    final=qnp.array(m@x+b,requires_grad=True)
    value=tape(final,x)
    gradient=returned@np.asarray(grad(final,x))
    return float(value),np.asarray(gradient,dtype=float)


