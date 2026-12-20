"""Post-prediction adjudication using the released candidate, source and patch semantics.

This module is not imported by the blind runner. No evaluator path consults the
case verdict, a stored example point, or the case repair annotation.
"""
from functools import lru_cache
import json
import math

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from production_corpus import pipelines as staged
from benchmark_panel import candidates as panel
from fresh_benchmark import native, pipelines as tape
from framework_regressions import family_controlled_adjoint, family_fusion, family_pauli
from qgc import engine
from . import runtime


FAMILIES = {m.GROUP:m for m in (family_controlled_adjoint,family_fusion,family_pauli)}


def _args(pair, x):
    names = pair["source_contract"]["parameters"]
    if isinstance(x, dict):
        if set(x)!=set(names):
            raise ValueError("assignment keys do not match source")
        return {n:float(x[n]) for n in names}
    return dict(zip(names,map(float,x),strict=True))


def _output(result):
    value, grad = result
    return float(value), np.atleast_1d(np.asarray(grad,dtype=float))


def truth(pair,x,high_precision=False):
    src = pair["source_contract"]
    point = _args(pair,x)
    if pair["study"]=="public_issues":
        f = FAMILIES[pair["source_family"]]
        fn = f.independent if high_precision else f.reference
        return _output(fn(point["t"]))
    if high_precision:
        return _output(engine.high_precision_reference(src,point))
    return _output(engine.oracle(src,point))


@lru_cache(maxsize=128)
def _native_node(src, variant, method):
    base = native._qnode(src,variant)
    if method=="parameter-shift":
        return base
    if method!="backprop":
        raise ValueError("Unsupported differentiation method")
    # Reuse the entire released quantum function and device; replace only the derivative method.
    return qml.QNode(base.func,base.device,interface="autograd",diff_method=method,max_diff=1)


def _native(pair,point,cfg,method="parameter-shift"):
    src=pair["source_contract"]
    node=_native_node(json.dumps(src,sort_keys=True),cfg["native"],method)
    x=pnp.array([point[p] for p in src["parameters"]],requires_grad=True)
    return float(node(x)), np.asarray(qml.jacobian(node)(x),dtype=float)


def _run(pair,cfg,point):
    src, study = pair["source_contract"], pair["study"]
    if study=="original":
        return engine.candidate_result(src,cfg,point)
    if study=="program_production":
        return staged.execute(src,cfg,point)
    if study=="twelve_families":
        return panel._observed(src,cfg["adapter"],point)
    if study=="fresh_eight":
        if "native" in cfg:
            return _native(pair,point,cfg)
        return tape.observe(src,cfg,point)
    if study=="public_issues":
        family=FAMILIES[pair["source_family"]]
        if cfg!=family.CANDIDATES[pair["variant"]]:
            raise ValueError("unexpected released public configuration")
        return family.observe(pair["variant"],point["t"])
    raise ValueError("unknown published dialect")


def original(pair,x):
    return _output(_run(pair,pair["candidate_config"],_args(pair,x)))


@lru_cache(maxsize=1)
def _compensated_fused():
    # Form the actual 4x4 *controlled* operators, preserving relative phase.
    # Recover the compensator of the |1> block using one nonzero source entry,
    # then check the full controlled operator, including the |0> block.
    def block():
        qml.H(1)
    fused=qml.transforms.single_qubit_fusion(block)
    c_fused=qml.ctrl(fused,control=0)
    c_original=qml.ctrl(block,control=0)
    u=np.array(qml.matrix(c_fused,wire_order=[0,1])())
    target=np.array(qml.matrix(c_original,wire_order=[0,1])())
    ratio=target[2,2]/u[2,2]
    phase=np.angle(ratio)
    test=np.diag([1,1,np.exp(1j*phase),np.exp(1j*phase)])@u
    if np.max(abs(test-target))>1e-12:
        raise ValueError("proposed phase does not restore this controlled operator")
    @qml.qnode(qml.device("default.qubit",wires=2),diff_method="backprop",interface="autograd")
    def execute(t):
        qml.RY(t,0)
        c_fused()
        qml.PhaseShift(phase,wires=0)
        return qml.expval(qml.X(0))
    return execute


def _new_structural(src,point,rule):
    # Execute the proposed guard on the archive's own parameterized PennyLane tape.
    ops=list(panel._operations(src,"backprop"))
    for i,(a,b) in enumerate(zip(ops,ops[1:])):
        if rule==runtime.GUARD_FUSION and a[0].startswith("R") and a[:2]==b[:2]:
            ops[i:i+2]=[(a[0],a[1],a[2]+b[2])]
            break
        rz,cx=(a,b) if a[0]=="RZ" else (b,a)
        if rule==runtime.GUARD_PHASE and rz[0]=="RZ" and cx[0]=="CX" and rz[1][0]!=cx[1][1]:
            ops[i:i+2]=[b,a]
            break
    names=src["parameters"]
    expr=[g["angle"] for g in src["gates"] if "angle" in g]
    coeff=np.array([engine._linear(e,names) for e in expr])
    x=np.array([point[n] for n in names])
    operands=pnp.array(np.array([engine._bias(e) for e in expr])+coeff@x,requires_grad=True)
    fun=panel._qnode(src["n_qubits"],tuple(ops),src["observable"],False)
    return float(fun(operands)),coeff.T@np.asarray(qml.grad(fun)(operands))


def _synth_with_tangent(src,point):
    # Snap the bound VALUE, retaining the original coefficient row for its tangent.
    names=src["parameters"]
    expr=[g["angle"] for g in src["gates"] if "angle" in g]
    coeff=np.array([engine._linear(e,names) for e in expr])
    angles=np.array([engine._bias(e) for e in expr])+coeff@[point[n] for n in names]
    k=np.rint(angles/(math.pi/4)).astype(int)
    mask=(k%2==1)&(abs(angles-k*math.pi/4)<=1e-12)
    angles[mask]=k[mask]*math.pi/4
    vals=pnp.array(angles,requires_grad=True)
    node=panel._qnode(src["n_qubits"],panel._operations(src,"backprop"),src["observable"],False)
    return float(node(vals)),coeff.T@np.asarray(qml.grad(node)(vals))


def _new_cnot(src,point):
    names=src["parameters"]
    expr=[g["angle"] for g in src["gates"] if "angle" in g]
    coeff=np.array([engine._linear(e,names) for e in expr])
    angles=np.array([engine._bias(e) for e in expr])+coeff@[point[n] for n in names]
    ops=panel._operations(src,"backprop")
    static=True
    compiled=[]
    for j,(op,wires,idx) in enumerate(ops):
        if op=="CX" and static:
            basis,_=tape._basis_bit(src,ops[:j],angles,wires[0])
            if basis==0:
                continue
            if basis==1:
                compiled.append(("RX",(wires[1],),(len(angles),)))
                continue
        compiled.append((op,wires,idx))
        if idx and np.any(coeff[idx[0]]):
            static=False
    vals=pnp.array([*angles,math.pi],requires_grad=True)
    fun=panel._qnode(src["n_qubits"],tuple(compiled),src["observable"],False)
    return float(fun(vals)),coeff.T@np.asarray(qml.grad(fun)(vals))[:len(coeff)]


def repaired(pair,row,patch,x):
    if row["source"]!=pair["source_contract"] or row["candidate"]!=pair["blind_candidate"]:
        raise ValueError("mismatched blind source or candidate")
    if patch is None:
        raise ValueError("missing proposed repair")
    src,cfg,base=pair["source_contract"],pair["candidate_config"],row["candidate"]
    pt=_args(pair,x)
    mode="release_native_executor"
    if pair["study"]=="original":
        new={**cfg,"fault":None}
        if engine.neutral_candidate(new,src)!=patch:
            raise ValueError("no released implementation of proposed original-coordinate patch")
        result=_run(pair,new,pt)
        scope="original map and complete transform sequence retained"
    elif pair["study"]=="program_production":
        new={**cfg,"rule":"chain"}
        if staged.neutral(src,new)!=patch:
            raise ValueError("no released staged configuration matches proposed patch")
        result=_run(pair,new,pt)
        scope="original affine stages and tape transforms retained"
    elif pair["study"]=="public_issues":
        f=FAMILIES[pair["source_family"]]
        if f==family_pauli and patch=={**base,"differentiation":"qml.grad of the QNode with diff_method='backprop'"}:
            result=f.observe("exp_backprop",pt["t"])
            scope="preserves exponential and source coordinates; switches differentiation method"
        elif f==family_controlled_adjoint and patch=={**base,"operation":"qml.H(0); qml.CRY(-t, wires=[0, 1])"}:
            if base["max_diff"]==2:
                result=f.observe("native_cry",pt["t"])
            else:
                old_node=f._qnode("native_cry")
                node=qml.QNode(old_node.func,old_node.device,interface="autograd",
                               diff_method=base["diff_method"],max_diff=base["max_diff"])
                value=pnp.array(pt["t"],requires_grad=True)
                result=node(value),qml.grad(node)(value)
                mode="independent_patch_on_release_backend"
            scope="preserves max_diff and shift method; replaces the wrapped operation with native CRY"
        elif f==family_fusion and patch==base+" "+runtime.FUSION_PHASE:
            fn=_compensated_fused()
            alpha=pnp.array(pt["t"],requires_grad=True)
            result=float(fn(alpha)),float(qml.grad(fn)(alpha))
            mode="independent_patch_on_release_backend"
            scope="retains fused block and restores the full two-wire operator with a phase on the control"
        else:
            raise ValueError("unsupported public patch")
    elif pair["study"]=="fresh_eight" and "native" in cfg:
        if patch!={**base,"derivative":runtime.NATIVE_BACKPROP}:
            raise ValueError("unknown native differentiation edit")
        result=_native(pair,pt,cfg,"backprop")
        mode="independent_patch_on_release_backend"
        scope="preserves original exponential/native gate graph; switches differentiation method"
    elif pair["study"]=="fresh_eight":
        rule=patch.get("tape_construction")
        if patch!={**base,"tape_construction":rule}:
            raise ValueError("unrecognized tape edit")
        if rule==runtime.GUARD_INTERN and cfg["kind"]=="angle_interning":
            result=tape.observe(src,{**cfg,"control":True},pt)
            scope="retains operand interning and adds original-coefficient equality"
        elif rule==runtime.GUARD_SYNTH and cfg["kind"]=="constant_synthesis":
            result=_synth_with_tangent(src,pt)
            mode="independent_patch_on_release_backend"
            scope="retains nearest-angle synthesis value and the original affine tangent"
        elif rule==runtime.GUARD_CNOT and cfg["kind"]=="basis_control":
            result=_new_cnot(src,pt)
            mode="independent_patch_on_release_backend"
            scope="retains basis specialization only for static source prefixes"
        else:
            raise ValueError("unrecognized dynamic tape patch")
    elif pair["study"]=="twelve_families":
        if patch=={**base,"differentiation":runtime.OCCURRENCE}:
            new={"adapter":"occurrence_shift"}
            if panel.blind_input(src,new)["candidate"]!=patch:
                raise ValueError("released occurrence-shift algorithm differs from submitted edit")
            result=_run(pair,new,pt)
            scope="retains circuit and readout; computes unclipped shifts independently at each occurrence"
        elif patch=={**base,"differentiation":runtime.CONJUGATE}:
            result=_run(pair,{"adapter":"hermitian_state"},pt)
            scope="retains state-derivative circuit and uses Hermitian contraction"
        elif patch=={**base,"phase_motion":runtime.GUARD_PHASE} or patch=={**base,"rotation_fusion":runtime.GUARD_FUSION}:
            rule=patch["phase_motion"] if patch["phase_motion"]==runtime.GUARD_PHASE else patch["rotation_fusion"]
            result=_new_structural(src,pt,rule)
            mode="independent_patch_on_release_backend"
            scope="restricts existing pass to commuting phase moves or equal-axis rotation merges"
        else:
            raise ValueError("unrecognized benchmark edit")
    else:
        raise ValueError("no repair executor for this dialect")
    v,g=_output(result)
    return v,g,mode,scope
