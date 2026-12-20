import json
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math

import numpy as np


I = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Y = np.array([[0,-1j],[1j,0]], dtype=complex)
Z = np.diag([1.,-1.]).astype(complex)
H = (X + Z) / math.sqrt(2)
AXIS = dict(X=X, Y=Y, Z=Z, I=I)
def tensor_product(factors):
    matrix = np.ones((1,1), dtype=complex)
    for f in factors:
        matrix = np.kron(matrix, f)
    return matrix


@lru_cache(maxsize=256)
def wire_matrix(n, op, wires):
    if op == "CX":
        src, dst = wires
        basis = np.arange(2**n)
        control = (basis >> (n-1-src)) & 1
        return np.eye(2**n)[:,basis ^ (control << (n-1-dst))]
    base = H if op=="H" else AXIS[op[-1]]
    return tensor_product([base if i==wires[0] else I for i in range(n)])


@dataclass(frozen=True)
class Gate:
    op: str
    wires: tuple
    bias: float
    coeff: np.ndarray

    def angle(self, x):
        return self.bias + np.dot(self.coeff,x)


def program(source):
    names = source["parameters"]
    gates = []
    for gate in source["gates"]:
        angle = gate.get("angle",{})
        offset = float(Fraction(angle.get("offset_radians","0"))) + math.pi*float(Fraction(angle.get("offset_pi","0")))
        coefficients = np.array([float(Fraction(angle.get("coefficients",{}).get(k,"0"))) for k in names])
        gates.append(Gate(gate["op"],tuple(gate["wires"]),offset,coefficients))
    return gates


def apply(state, n, gate, angle=0.):
    base = wire_matrix(n,gate.op,gate.wires)
    if gate.op.startswith("R"):
        return math.cos(angle/2)*state - 1j*math.sin(angle/2)*(base@state)
    return base@state


def state_of(n, gates, x, change=None):
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1
    for i,g in enumerate(gates):
        angle = g.angle(x) if change is None or change[0]!=i else change[1]
        state = apply(state,n,g,angle)
    return state


def expectation(state, obs):
    return float(np.vdot(state,obs@state).real)


def _guarded_tape(n, gates, x, kind):
    seen = []
    result = []
    prefix = np.zeros(2**n, dtype=complex)
    prefix[0] = 1
    static = True
    for gate in gates:
        chosen = gate
        angle = gate.angle(x)
        if gate.op == "CX" and (kind.startswith("At each CNOT")):
            src,dst = gate.wires
            one = np.arange(2**n) & (1 << (n-1-src)) != 0
            if np.linalg.norm(prefix[one])<=1e-12:
                chosen = None
            elif np.linalg.norm(prefix[~one])<=1e-12:
                chosen = Gate("X",(dst,),0.,gate.coeff)
        if gate.op.startswith("R"):
            if kind.startswith("Build an operand"):
                for other in seen:
                    if other.op==gate.op and abs(math.remainder(angle-other.angle(x),math.tau))<=1e-12:
                        chosen = Gate(gate.op,gate.wires,other.bias,other.coeff)
                        break
                else:
                    seen.append(gate)
            elif kind.startswith("For each rotation evaluate"):
                k = round(angle/(math.pi/4))
                if k%2 and abs(angle-k*math.pi/4)<=1e-12:
                    target = k*math.pi/4
                    chosen = Gate(gate.op,gate.wires,target,np.zeros_like(x))
        if chosen is not None:
            result.append(chosen)
        prefix = apply(prefix,n,gate,angle)
        static = static and not np.any(gate.coeff)
    return result


def _structural_passes(gates, cfg):
    result = list(gates)
    for i,(a,b) in enumerate(zip(result,result[1:])):
        rz, cx = (a,b) if a.op=="RZ" else (b,a)
        if rz.op=="RZ" and cx.op=="CX":
            move = cfg["phase_motion"].startswith("Swap the first") and rz.wires[0]==cx.wires[1]
            if move:
                result[i:i+2] = [b,a]
                break
    for i,(a,b) in enumerate(zip(result,result[1:])):
        if a.op.startswith("R") and b.op.startswith("R") and a.wires==b.wires:
            fuse = cfg["rotation_fusion"].startswith("Fuse the first") and a.op!=b.op
            if fuse:
                result[i:i+2] = [Gate(a.op,a.wires,a.bias+b.bias,a.coeff+b.coeff)]
                break
    return result


def _evaluate_algebra(source, gates, cfg, x, obs, value_only=False):
    n = source["n_qubits"]
    if "tape_construction" in cfg:
        gates = _guarded_tape(n,gates,x,cfg["tape_construction"])
    else:
        gates = _structural_passes(gates,cfg)
    state = state_of(n,gates,x)
    val = expectation(state,obs)
    if value_only:
        return val
    rule = cfg["differentiation"]
    if rule.startswith("For each original coordinate"):
        gradients = []
        for vec in np.eye(len(x))*(math.pi/2):
            plus = expectation(state_of(n,gates,x+vec),obs)
            minus = expectation(state_of(n,gates,x-vec),obs)
            gradients.append((plus-minus)/2)
        return val, np.array(gradients)
    gradient = np.zeros_like(x)
    cache = {}
    for i,g in enumerate(gates):
        if not np.any(g.coeff):
            continue
        angle = g.angle(x)
        key = (g.op,g.wires)
        if rule.startswith("Visit rotation occurrences") and key in cache:
            partial = cache[key]
        elif rule.startswith("For each rotating gate"):
            ds = (state_of(n,gates,x,(i,angle+math.pi)) - state_of(n,gates,x,(i,angle-math.pi)))/4
            partial = 2 * np.dot(ds,obs@state).real
        else:
            plus,minus = angle+math.pi/2,angle-math.pi/2
            if "clip(" in rule:
                plus,minus = np.clip([plus,minus],-math.pi,math.pi)
            partial = (expectation(state_of(n,gates,x,(i,plus)),obs)-expectation(state_of(n,gates,x,(i,minus)),obs))/2
            cache[key] = partial
        gradient += g.coeff*partial
    return val, gradient


def _framework(source, cfg):
    import pennylane as qml
    from pennylane import numpy as qnp
    paulis = dict(X=qml.X,Y=qml.Y,Z=qml.Z,I=qml.Identity)
    rotations = dict(RX=qml.RX,RY=qml.RY,RZ=qml.RZ)
    if isinstance(cfg,str):
        def block():
            qml.H(1)
        fused = "single_qubit_fusion" in cfg
        selected = qml.transforms.single_qubit_fusion(block) if fused else block
        @qml.qnode(qml.device("default.qubit",wires=2),interface="autograd",diff_method="backprop")
        def circuit(theta):
            qml.RY(theta[0],0)
            qml.ctrl(selected,control=0)()
            return qml.expval(qml.X(0))
    elif "operation" in cfg:
        method = cfg.get("diff_method","parameter-shift")
        @qml.qnode(qml.device("default.qubit",wires=2),interface="autograd",
                   diff_method=method,max_diff=cfg.get("max_diff",1))
        def circuit(theta):
            t = theta[0]
            if "qml.H(0)" in cfg["operation"]:
                qml.H(0)
                qml.ctrl(qml.adjoint(qml.RY(t,wires=1)), control=0)
                return qml.expval(qml.X(0))
            if "qml.PauliRot" in cfg["operation"]:
                qml.PauliRot(t,"XX",wires=[0,1])
            else:
                qml.exp(qml.X(0) @ qml.X(1),coeff=-0.5j*t)
            return qml.expval(qml.Z(0))
    else:
        gates = program(source)
        method = "backprop" if "backprop" in cfg["derivative"] else "parameter-shift"
        exponential = "qml.exp(" in cfg["rotation_operations"]
        @qml.qnode(qml.device("default.qubit",wires=source["n_qubits"]),
                   interface="autograd",diff_method=method,max_diff=1)
        def circuit(theta):
            for gate in gates:
                if gate.op=="H":
                    qml.H(wires=gate.wires)
                elif gate.op=="CX":
                    qml.CNOT(wires=gate.wires)
                else:
                    angle = gate.bias + sum(c*theta[i] for i,c in enumerate(gate.coeff) if c)
                    if exponential and np.any(gate.coeff):
                        qml.exp(paulis[gate.op[-1]](wires=gate.wires),coeff=-0.5j*angle)
                    else:
                        rotations[gate.op](angle,wires=gate.wires)
            return qml.expval(qml.prod(*[paulis[op](wires=i) for i,op in enumerate(source["observable"])]))
    derivative = qml.jacobian(circuit)
    def run(x):
        t = qnp.array(x,dtype=float,requires_grad=True)
        return float(circuit(t)), np.asarray(derivative(t),dtype=float).reshape(-1)
    def value(x):
        return float(circuit(qnp.array(x,dtype=float,requires_grad=True)))
    return run, value


@lru_cache(maxsize=256)
def _build(src_json, candidate_json):
    source,cfg = json.loads(src_json),json.loads(candidate_json)
    if isinstance(cfg,str) or "operation" in cfg or "backend" in cfg:
        return _framework(source,cfg)
    gates = program(source)
    obs = tensor_product([AXIS[p] for p in source["observable"]])
    def run(x):
        return _evaluate_algebra(source,gates,cfg,np.asarray(x,dtype=float),obs)
    def value(x):
        return _evaluate_algebra(source,gates,cfg,np.asarray(x,dtype=float),obs,value_only=True)
    return run, value


def candidate(row,x,override=None):
    config = row["candidate"] if override is None else override
    func, _ = _build(json.dumps(row["source"],sort_keys=True),json.dumps(config,sort_keys=True))
    return func(x)


