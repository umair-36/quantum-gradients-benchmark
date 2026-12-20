"""Trusted implementations and an isolated worker for the new blind comparison."""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"quantum_gradient_corpus"/"src"))

import numpy as np
from qgc import engine
from qgc.worker import CaseWorker, MESSAGE_LIMIT, _memory_limit, _guard, _emit, _read_lines

# The same neutral algorithm fields drive execution and appear in the blind prompt.
DEFAULT={"rotation_fusion":"none","phase_motion":"none","observable_index":"source wire order",
         "differentiation":"backpropagate through the gate angles; multiply by the affine coefficient transpose"}
CONFIGS={
    "backprop": {},
    "occurrence_shift": {"differentiation":"For each gate occurrence k, evaluate the full circuit with only angle k shifted by +pi/2 and -pi/2; multiply the half-difference by its original parameter coefficients and sum across k."},
    "shared_shift": {"differentiation":"For each original coordinate j, evaluate the full circuit at theta + (pi/2) e_j and theta - (pi/2) e_j; return half the difference."},
    "occurrence_cache": {"differentiation":"Visit rotation occurrences with nonzero original coefficients in circuit order. Compute the half-difference of full-circuit expectations at the gate angle +/- pi/2. Within this assignment, reuse the first half-difference for each (rotation axis, wire) key, multiplying by each occurrence's original affine coefficients and summing."},
    "clipped_shift": {"differentiation":"For each gate occurrence k use its affine coefficients times a half-difference of full-circuit expectations. Replace only the k-th angle with clip(a_k + pi/2, -pi, pi) or clip(a_k - pi/2, -pi, pi) for the two evaluations. Sum all occurrence contributions."},
    "bilinear_state": {"differentiation":"For each rotating gate, compute dpsi/da as (psi(a+pi)-psi(a-pi))/4, shifting only that gate. For O the source Pauli product, take twice the real part of sum_i dpsi[i] * (O @ psi)[i]. Apply the original affine coefficient transpose."},
    "hermitian_state": {"differentiation":"For each rotating gate, compute dpsi/da as (psi(a+pi)-psi(a-pi))/4, shifting only that gate. Contract with twice the real part of sum_i conjugate(dpsi[i]) * (O @ psi)[i]. Apply the original affine coefficient transpose."},
    "observable_axes": {"observable_index":"read the Pauli word from right to left when enumerating device wires from 0 upwards"},
    "target_phase_motion": {"phase_motion":"Swap the first adjacent RZ and CX in either order for which the RZ is on the target wire, then keep the remaining operations in their supplied order."},
    "axis_fusion": {"rotation_fusion":"Fuse the first adjacent single-qubit rotations on the same wire with different axes into one rotation on the first axis using the sum of both angles."}
}
CONTROLS={"backprop","occurrence_shift","hermitian_state"}
FAULT_PRIORITY=["occurrence_cache","target_phase_motion","axis_fusion","shared_shift","bilinear_state","clipped_shift","observable_axes"]


def _dynamic(g):
    return any(engine._ratio(v) for v in g.get("angle",{}).get("coefficients",{}).values())


def _pair(a,b,adapter):
    if adapter=="axis_fusion":
        return (a["op"].startswith("R") and b["op"].startswith("R") and a["op"]!=b["op"] and a["wires"]==b["wires"])
    if {a["op"],b["op"]}=={"RZ","CX"}:
        r,c=(a,b) if a["op"]=="RZ" else (b,a)
        return r["wires"][0]==c["wires"][1]
    return False


def eligible(ir,adapter):
    gates=ir["gates"]
    if adapter in ("target_phase_motion","axis_fusion"):
        # Evaluate eligibility of precisely the first pair the optimizer would change.
        pair=next(((a,b) for a,b in zip(gates,gates[1:]) if _pair(a,b,adapter)),None)
        return bool(pair and any(_dynamic(g) for g in pair))
    if adapter=="shared_shift":
        for p in ir["parameters"]:
            col=[engine._ratio(g["angle"]["coefficients"].get(p,"0")) for g in gates if "angle" in g]
            if sum(x!=0 for x in col)>1 or any(abs(x) not in (0,1) for x in col):
                return True
        return False
    if adapter=="occurrence_cache":
        prior={}
        for i,g in enumerate(gates):
            if not _dynamic(g):
                continue
            key=(g["op"],tuple(g["wires"]))
            if key in prior:
                w=g["wires"][0]
                if any(w in h["wires"] and h["op"]!=g["op"] for h in gates[prior[key]+1:i]):
                    return True
            prior[key]=i
        return False
    if adapter=="bilinear_state":
        return any(_dynamic(g) and g["op"] in ("RX","RZ") for g in gates)
    if adapter=="observable_axes":
        return ir["observable"] != ir["observable"][::-1]
    return any(_dynamic(g) for g in gates)


def blind_input(source_ir,candidate_config):
    from qgc.evaluation import blind_input as base_blind
    if set(candidate_config)!={"adapter"} or candidate_config["adapter"] not in CONFIGS:
        raise ValueError("Unsupported candidate configuration")
    blind=base_blind(source_ir,engine.candidate_config())
    algo={**DEFAULT,**CONFIGS[candidate_config["adapter"]]}
    blind["candidate"]={"gate_angles":"offset_radians + pi*offset_pi + sum_j c_kj*theta_j",
                        "initial_state":"zero","state_order":"q0 most significant",**algo}
    blind["constraints"]["diff_method"]="as specified in the candidate algorithm"
    return blind


def _operations(source,adapter):
    ops=[]
    angle_index=0
    for g in source["gates"]:
        rotating="angle" in g
        ops.append((g["op"],tuple(g["wires"]),(angle_index,) if rotating else ()))
        angle_index+=int(rotating)
    if adapter in ("axis_fusion","target_phase_motion"):
        for i,(a,b) in enumerate(zip(source["gates"],source["gates"][1:])):
            if _pair(a,b,adapter):
                if adapter=="axis_fusion":
                    op,w,idx=ops[i]
                    ops[i:i+2]=[(op,w,idx+ops[i+1][2])]
                else:
                    ops[i],ops[i+1]=ops[i+1],ops[i]
                break
    return tuple(ops)


@functools.lru_cache(maxsize=128)
def _qnode(n,ops,obs,return_state):
    import pennylane as qml
    operations={"RX":qml.RX,"RY":qml.RY,"RZ":qml.RZ,"H":qml.Hadamard,"CX":qml.CNOT}
    paulis={"I":qml.Identity,"X":qml.X,"Y":qml.Y,"Z":qml.Z}
    @qml.qnode(qml.device("default.qubit",wires=n),interface="autograd",diff_method="backprop")
    def circuit(angles):
        for op,w,indices in ops:
            if indices:
                operations[op](sum(angles[...,i] for i in indices),wires=w)
            else:
                operations[op](wires=w)
        if return_state:
            return qml.state()
        return qml.expval(functools.reduce(lambda a,b:a@b,[paulis[p](i) for i,p in enumerate(obs)]))
    return circuit


def _observed(source,adapter,point):
    import pennylane as qml
    from pennylane import numpy as pnp
    pars=source["parameters"]
    rotations=[g for g in source["gates"] if "angle" in g]
    C=np.array([engine._linear(g["angle"],pars) for g in rotations])
    b=np.array([engine._bias(g["angle"]) for g in rotations])
    x=np.array([point[p] for p in pars])
    a=b+C@x
    ops=_operations(source,adapter)
    obs=source["observable"][::-1] if adapter=="observable_axes" else source["observable"]
    fun=_qnode(source["n_qubits"],ops,obs,False)
    v=float(fun(a))
    if adapter=="shared_shift":
        delta=(np.pi/2)*C.T
        grad=(np.asarray(fun(a+delta))-np.asarray(fun(a-delta)))/2
    elif adapter in {"occurrence_shift","occurrence_cache","clipped_shift","bilinear_state","hermitian_state"}:
        active=np.flatnonzero(C.any(axis=1))
        state_mode=adapter in ("bilinear_state","hermitian_state")
        step=np.pi if state_mode else np.pi/2
        plus=np.tile(a,(len(active),1)); minus=plus.copy()
        for row,k in enumerate(active):
            plus[row,k]+=step
            minus[row,k]-=step
            if adapter=="clipped_shift":
                plus[row,k]=np.clip(plus[row,k],-np.pi,np.pi)
                minus[row,k]=np.clip(minus[row,k],-np.pi,np.pi)
        if state_mode:
            state=_qnode(source["n_qubits"],ops,obs,True)
            psi=np.asarray(state(a))
            dpsi=(np.asarray(state(plus))-np.asarray(state(minus)))/4
            pauli=functools.reduce(np.kron,[engine.PAULIS[p] for p in obs])
            tangents=dpsi.conj() if adapter=="hermitian_state" else dpsi
            partials=2*(tangents@(pauli@psi)).real
        else:
            partials=(np.asarray(fun(plus))-np.asarray(fun(minus)))/2
            if adapter=="occurrence_cache":
                memo={}
                partials=np.array([memo.setdefault((rotations[k]["op"],tuple(rotations[k]["wires"])),d)
                                   for k,d in zip(active,partials,strict=True)])
        grad=C[active].T@partials
    else:
        grad=C.T@np.asarray(qml.grad(fun)(pnp.array(a,requires_grad=True)))
    return v,np.asarray(grad,dtype=float)


def _check(source,config,point):
    started=time.perf_counter()
    result=dict(label="execution_error",support_status="unchecked",forward_status="unchecked",derivative_status="unchecked",
                confirmation_status="unchecked",expected_value=None,observed_value=None,expected_gradient=None,observed_gradient=None,
                evidence_scope="numerical_instance",oracle_version="primitive-tangent-v1",tolerances=engine.TOLERANCES.copy())
    try:
        engine.validate_source(source); engine.validate_assignment(point,source)
        if set(config)!={"adapter"} or config["adapter"] not in CONFIGS:
            raise ValueError("Unknown candidate")
        adapter=config["adapter"]
        result["support_status"]="supported"
        ref,g=engine.oracle(source,point)
        value,grad=_observed(source,adapter,point)
        if grad.shape!=(len(g),) or not np.isfinite(value) or not np.all(np.isfinite(grad)):
            raise ValueError("Bad numerical output")
        tol=engine.TOLERANCES
        ve=abs(ref-value)/tol["value_atol"]
        ge=float(np.max(abs(grad-np.array(g))/(tol["gradient_atol"]+tol["gradient_rtol"]*np.abs(g))))
        result.update(expected_value=ref,expected_gradient=g,observed_value=value,observed_gradient=list(map(float,grad)),
                      forward_status="agree" if ve<=1 else "disagree",derivative_status="agree" if ge<=1 else "disagree",
                      confirmation_status="tangent_reference",label="preserved")
        if max(ve,ge)>.5:
            v2,g2=engine.high_precision_reference(source,point)
            result["independent_check"]=dict(method="60-digit gate-occurrence shifts",value=v2,gradient=g2)
            if abs(ref-v2)>1e-12 or max(abs(g-gold) for g,gold in zip(g,g2))>1e-11 or any(abs(r-1)<.02 for r in [ve,ge]):
                result.update(label="inconclusive",confirmation_status="numerical_margin")
            elif max(ve,ge)>1 and adapter in CONTROLS:
                result.update(label="inconclusive",confirmation_status="requires_clean_replay_and_minimization")
            else:
                result.update(label="forward_mismatch" if ve>1 else "silent_gradient_mismatch" if ge>1 else "preserved",
                              confirmation_status="independent_reference_agrees")
    except Exception as exc:
        result.update(error_type=type(exc).__name__,label="execution_error")
    result["runtime_seconds"]=time.perf_counter()-started
    return result


class PanelWorker(CaseWorker):
    """Use the release's JSON-only worker protocol, guard, memory limit and per-case deadline."""
    def _start(self):
        self.scratch=tempfile.TemporaryDirectory(prefix="qgc-benchmark-evaluator-")
        tmp=self.scratch.name
        env={k:os.environ[k] for k in ("SystemRoot","WINDIR","SystemDrive","PATH","PATHEXT") if k in os.environ}
        env.update(HOME=tmp,USERPROFILE=tmp,APPDATA=tmp,LOCALAPPDATA=tmp,TMP=tmp,TEMP=tmp,TMPDIR=tmp,
                   MPLCONFIGDIR=tmp,MPLBACKEND="Agg",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
        self.inbox=queue.Queue()
        self.process=subprocess.Popen([sys.executable,"-I","-B","-u",str(Path(__file__).resolve())],
                     cwd=tmp,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                     text=True,encoding="utf-8",bufsize=1)
        threading.Thread(target=_read_lines,args=(self.process.stdout,self.inbox),daemon=True).start()
        try:
            hello=self.inbox.get(timeout=60)
        except queue.Empty:
            hello=None
        if not hello or not hello.get("ready"):
            self.close()
            raise RuntimeError("Isolated benchmark worker failed to initialize")


if __name__=="__main__":
    _memory_limit(); sys.addaudithook(_guard)
    import pennylane
    _emit({"ready":True})
    for line in sys.stdin:
        try:
            if len(line)>MESSAGE_LIMIT:
                raise ValueError("oversized input")
            r=json.loads(line)
            _emit(_check(r["source"],r["candidate"],r["assignment"]))
        except Exception as exc:
            _emit({"error_type":type(exc).__name__})

