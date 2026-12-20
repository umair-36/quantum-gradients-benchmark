"""Black-box access to the released, executable candidates for external tools.

Only build() reads canonical records. It emits the minimal private executable
settings linked to the already published blind source and opaque invocation ID.
The live callback consumes these settings; the gradient checker sees numbers.
No stored observations or reference/inspection routines are involved.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().parent/"private"/"execution.jsonl"
RELEASE = ROOT/"production_corpus"/"output"


def _packed(x):
    return json.dumps(x, sort_keys=True, separators=(",",":"), ensure_ascii=True, allow_nan=False)


def _digest(x):
    return hashlib.sha256(_packed(x).encode()).hexdigest()


def invocation_id(pair_id):
    return "x-" + _digest(["released invocation v1", pair_id])[:24]


def build():
    """Project executable-only fields; match source and visible candidate exactly."""
    by_contract = {}
    for line in (RELEASE/"blind"/"cases.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        bid = row.pop("id")
        key = _packed([row["source"],row["candidate"]])
        if bid != "b-"+_digest(row)[:24] or key in by_contract:
            raise ValueError("Unexpected blind identity or duplicate contract")
        by_contract[key] = bid
    records = []
    with (RELEASE/"cases.jsonl").open(encoding="utf8") as file:
        for line in file:
            pair = json.loads(line)
            key = _packed([pair["source_contract"],pair["blind_candidate"]])
            cfg = pair["candidate_config"]
            if _digest(cfg)!=pair["candidate_hash"] or _digest(pair["source_contract"])!=pair["source_hash"]:
                raise ValueError("Corrupt executable fields")
            record = dict(invocation_id=invocation_id(pair["pair_id"]),blind_id=by_contract[key],
                          study=pair["study"],config=cfg)
            if pair["study"]=="public_issues":
                record.update(family=pair["source_family"],variant=pair["variant"])
            records.append(record)
    if (len({r["invocation_id"] for r in records})!=len(records)
            or set(by_contract.values())!={r["blind_id"] for r in records}):
        raise ValueError("Incomplete or ambiguous execution bridge")
    return sorted(records,key=lambda r:r["invocation_id"])


@dataclass
class ReleasedCandidate:
    names: tuple
    bounds: np.ndarray
    backend: str
    _joint: object
    _forward: object

    def _vector(self,x):
        # Keep separate from the scientific domain check so a tensor checker
        # cannot silently discard imaginary, nonfinite, or out-of-range inputs.
        if np.iscomplexobj(x):
            raise ValueError("Original parameters are real")
        vec = np.asarray(x,dtype=float)
        if vec.shape!=(len(self.names),) or not np.all(np.isfinite(vec)):
            raise ValueError("Invalid original-coordinate vector")
        if np.any(vec<self.bounds[:,0]) or np.any(vec>self.bounds[:,1]):
            raise ValueError("Outside the declared domain")
        return tuple(vec)

    def value(self,x):
        v=float(self._forward(self._vector(x)))
        if not np.isfinite(v):
            raise ArithmeticError("Nonfinite released output")
        return v

    def gradient(self,x):
        _,grad=self._joint(self._vector(x))
        grad=np.atleast_1d(np.asarray(grad,dtype=float))
        if grad.shape!=(len(self.names),) or not np.all(np.isfinite(grad)):
            raise ArithmeticError("Invalid released gradient")
        return grad


def adapt(row,execution_record):
    """Bind the original executor to a single blind source and private configuration."""
    # production_corpus registers the original qgc source directory.
    from production_corpus import pipelines as staged
    from qgc import engine
    from benchmark_panel import candidates as panel
    from fresh_benchmark import native, pipelines as tape
    from pennylane import numpy as pnp

    rec=execution_record
    if rec["blind_id"]!=row["id"]:
        raise ValueError("Wrong invocation for this blind input")
    src,cfg=row["source"],rec["config"]
    names=tuple(src["parameters"])
    if tuple(row["coordinates"]["ordered_parameters"])!=names or tuple(row["coordinates"]["trainable"])!=names:
        raise ValueError("Unsupported original-coordinate contract")
    bounds=np.array([src["domains"][n] for n in names],dtype=float)
    def point(x):
        return dict(zip(names,map(float,x),strict=True))
    fwd=None
    study=rec["study"]
    if study=="original":
        def joint(x):
            return engine.candidate_result(src,cfg,point(x))
    elif study=="program_production":
        def joint(x):
            return staged.execute(src,cfg,point(x))
    elif study=="twelve_families":
        def joint(x):
            return panel._observed(src,cfg["adapter"],point(x))
        rotations=[g["angle"] for g in src["gates"] if "angle" in g]
        matrix=np.array([engine._linear(g,names) for g in rotations])
        bias=np.array([engine._bias(g) for g in rotations])
        obs=src["observable"][::-1] if cfg["adapter"]=="observable_axes" else src["observable"]
        fn=panel._qnode(src["n_qubits"],panel._operations(src,cfg["adapter"]),obs,False)
        def fwd(x):
            return fn(bias+matrix@x)
    elif study=="fresh_eight" and "native" in cfg:
        import pennylane as qml
        node=native._qnode(json.dumps(src,sort_keys=True),cfg["native"])
        jac=qml.jacobian(node)
        def joint(x):
            t=pnp.array(x,requires_grad=True)
            return node(t),jac(t)
        def fwd(x):
            return node(pnp.array(x,requires_grad=True))
    elif study=="fresh_eight" and "kind" in cfg:
        def joint(x):
            return tape.observe(src,cfg,point(x))
        def fwd(x):
            ops,args,_=tape._compile(src,cfg,point(x))
            return panel._qnode(src["n_qubits"],ops,src["observable"],False)(pnp.array(args,requires_grad=True))
    elif study=="public_issues":
        from framework_regressions import family_controlled_adjoint, family_fusion, family_pauli
        families={m.GROUP:m for m in (family_controlled_adjoint,family_fusion,family_pauli)}
        family,variant=families[rec["family"]],rec["variant"]
        if family.CANDIDATES[variant]!=cfg or family.SOURCE!=src:
            raise ValueError("Published native family configuration changed")
        node=family._circuit(variant,1) if family is family_fusion else family._qnode(variant)
        def joint(x):
            return family.observe(variant,float(x[0]))
        def fwd(x):
            return node(pnp.array(float(x[0]),requires_grad=True))
    else:
        raise ValueError("Unknown release executor")
    if fwd is None:
        # These two published routines expose only a joint output. Preserve their
        # actual forward path at every finite-difference point, including branches.
        joint=lru_cache(maxsize=24)(joint)
        def fwd(x):
            return joint(x)[0]
    return ReleasedCandidate(names,bounds,"release/"+study,joint,fwd)


if __name__=="__main__":
    records=build()
    MANIFEST.parent.mkdir(exist_ok=True,parents=True)
    tmp=MANIFEST.with_suffix(".tmp")
    tmp.write_text("".join(_packed(r)+"\n" for r in records),encoding="utf8")
    tmp.replace(MANIFEST)
    print(f"{len(records)} released executable settings for {len({r['blind_id'] for r in records})} blind inputs")
