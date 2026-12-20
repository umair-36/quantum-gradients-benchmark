"""Independent interpreter for blind primitive sources and their visible coordinate adapters.

Source values use a NumPy tensor statevector and numerical derivatives of that scalar.
The candidate separately constructs a PennyLane tape and differentiates its declared
coordinate frame with Autograd. No stored answers or corpus executors are loaded.
"""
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


_I = np.eye(2, dtype=complex)
_PAULI = {"I": _I, "X":np.array([[0,1],[1,0]],complex),
          "Y":np.array([[0,-1j],[1j,0]],complex), "Z":np.diag([1.,-1.])}
_H = np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
_CX = np.eye(4,dtype=complex)[[0,1,3,2]]


@lru_cache(maxsize=1024)
def _source(source_key):
    src=json.loads(source_key)
    if src["wire_order"]!="q0_most_significant" or src["initial_state"]!="zero":
        raise ValueError("unsupported initial state or wire order")
    n, names=src["n_qubits"], src["parameters"]
    ops=[]
    scales = np.zeros(len(names))
    for g in src["gates"]:
        if g["op"] not in {"H","CX","RX","RY","RZ"}:
            raise ValueError("nonprimitive source gate")
        wires = list(g["wires"])
        front = wires+[w for w in range(n) if w not in wires]
        vec, offset = _affine(g["angle"],names) if "angle" in g else (np.zeros(len(names)),0.)
        scales += np.abs(vec)
        ops.append((g["op"],vec,offset,front,np.argsort(front),2**len(wires)))
    obs=reduce(np.kron,[_PAULI[p] for p in src["observable"]])
    return n,ops,obs,scales, np.array([src["domains"][p] for p in names])


def _native_value(compiled,x):
    n, ops, obs, _,_ = compiled
    state=np.zeros((2,)*n,complex)
    state.flat[0]=1
    for op,vec,offset,front,undo,first_dim in ops:
        if op=="H":
            mat=_H
        elif op=="CX":
            mat=_CX
        else:
            half=(offset+vec @ x)/2
            mat=np.cos(half)*_I - 1j*np.sin(half)*_PAULI[op[1]]
        view=state.transpose(front).reshape(first_dim,-1)
        state=(mat@view).reshape((2,)*n).transpose(undo)
    psi=state.ravel()
    return float(np.vdot(psi,obs@psi).real)


def source_value(row,x):
    return _native_value(_source(_key(row["source"])),np.asarray(x,dtype=float))


def reference(row,x):
    """Fourth-order finite differences on the original program within its domains."""
    src=_source(_key(row["source"]))
    x=np.asarray(x,dtype=float)
    value=_native_value(src,x)
    _,_,_,scales,domains=src
    grad=np.empty_like(x)
    for i,(lo,hi) in enumerate(domains):
        # Sum of absolute affine gate coefficients bounds the observable's
        # highest angular frequency along this coordinate. Limit h*frequency.
        h=min(0.001/max(1.,scales[i]),(hi-lo)/8)
        def f(k):
            point=x.copy()
            point[i]+=k*h
            return _native_value(src,point)
        if x[i]-2*h>=lo and x[i]+2*h<=hi:
            grad[i]=(f(-2)-8*f(-1)+8*f(1)-f(2))/(12*h)
        else:
            d=1 if x[i]-2*h<lo else -1
            grad[i]=d*(-25*value+48*f(d)-36*f(2*d)+16*f(3*d)-3*f(4*d))/(12*h)
    return value,grad


def supports(row):
    candidate=row["candidate"]
    return isinstance(candidate,dict) and ("coordinates" in candidate or "coordinate_stages_in_application_order" in candidate)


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


def forward(row,x,override=None):
    from pennylane import numpy as qnp
    c=row["candidate"] if override is None else override
    tape,_,m,b,_=_candidate(_key(row["source"]),_key(c))
    x=np.asarray(x,dtype=float)
    return float(tape(qnp.array(m@x+b,requires_grad=True),x))


def propose_repair(row):
    """Restore the visible gradient multiplier and differentiable gate bindings."""
    c=deepcopy(row["candidate"])
    names=row["source"]["parameters"]
    matrix,_=_coordinates(c,names)
    if "coordinate_stages_in_application_order" in c:
        c["returned_gradient_left_multiplier"]=matrix.T.tolist()
    else:
        c["gradient"]["matrix"]=matrix.tolist()
        c["repeated_coordinate_input"]="use differentiable binding at every occurrence"
        c["rx_emission"]="emit every operation"
    return None if c==row["candidate"] else c
