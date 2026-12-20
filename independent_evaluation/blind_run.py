"""The prediction pass reads blind cases only and writes an auditable prediction receipt."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLIND = ROOT/"production_corpus/output/blind/cases.jsonl"
OUT = HERE/"output"
IMPLEMENTATION = ["PROTOCOL.md","blind_run.py","checker.py","runtime.py","probes.py","__init__.py"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj, lines=False):
    path.parent.mkdir(exist_ok=True,parents=True)
    content = ("".join(json.dumps(item,sort_keys=True,allow_nan=False)+"\n" for item in obj)
               if lines else json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(content,encoding="utf8")
    tmp.replace(path)


def audit_worker():
    # Verify the Python-level filesystem and network boundary inside each inference worker.
    allowed = {os.path.normcase(str(x)) for x in [BLIND, *(HERE/name for name in IMPLEMENTATION)]}
    workspace = os.path.normcase(str(ROOT)) + os.sep
    venv = os.path.normcase(str(ROOT/"quantum_gradient_corpus/.venv")) + os.sep
    def audit(event,args):
        if event in {"socket.connect","socket.getaddrinfo","socket.sendto","subprocess.Popen","sqlite3.connect"}:
            raise PermissionError("Offline prediction worker: "+event)
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            p=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if p.startswith(workspace) and not p.startswith(venv) and p not in allowed:
                # Libraries probe optional configuration in their working directory.
                # Behave like an empty directory; no private file becomes readable.
                raise FileNotFoundError(2,"Unavailable in blind worker",p)
    sys.addaudithook(audit)


def self_slope(row, x, module):
    # Symmetric interior and inward endpoint stencils. h shrinks for strongly scaled gates.
    from fractions import Fraction
    names=row["source"]["parameters"]
    grad=[]
    for i,name in enumerate(names):
        lo,hi=row["source"]["domains"][name]
        strength=sum(abs(float(Fraction(g.get("angle",{}).get("coefficients",{}).get(name,"0"))))
                     for g in row["source"]["gates"] if isinstance(g,dict))
        h=min(1e-3/max(1.,strength), (hi-lo)/10)
        if x[i]-2*h>=lo and x[i]+2*h<=hi:
            offsets,weights=(-2,-1,1,2),(1,-8,8,-1)
        elif x[i]-2*h<lo:
            offsets,weights=(0,1,2,3,4),(-25,48,-36,16,-3)
        else:
            offsets,weights=(0,-1,-2,-3,-4),(25,-48,36,-16,3)
        vals=[]
        for k in offsets:
            y=x.copy()
            y[i]+=k*h
            vals.append(module.forward(row,y))
        grad.append(float(np.dot(weights,vals)/(12*h)))
    return np.array(grad)


def deltas(ref,v,gold,g,tol):
    return (abs(ref-v)/tol["value_atol"],float(np.max(np.abs(gold-g)/(tol["gradient_atol"]+tol["gradient_rtol"]*np.abs(gold)))))


def predict(row):
    from . import checker, probes, runtime
    mods=[m for m in (checker,runtime) if m.supports(row)]
    if len(mods)!=1:
        return {"id":row["id"],"status":"unsupported","reason":"ambiguous or unknown candidate","probes":[]}
    m=mods[0]
    tol=row["execution"]["tolerances"]
    data=[]
    try:
        pts=probes.points(row,salt="discovery",count=20)
        for xx in pts:
            x=np.asarray(xx,dtype=float)
            names=row["source"]["parameters"]
            assert x.shape==(len(names),) and all(row["source"]["domains"][n][0]<=val<=row["source"]["domains"][n][1] for n,val in zip(names,x,strict=True))
            v0,g0=m.reference(row,x)
            v,g=m.candidate(row,x)
            own=self_slope(row,x,m)
            rv,rg=deltas(v0,v,np.array(g0),np.array(g),tol)
            _,ro=deltas(v,v,own,np.array(g),tol)
            if not all(np.isfinite([rv,rg,ro])):
                raise ArithmeticError("nonfinite predicted result")
            data.append(dict(x=x.tolist(),source_value=float(v0),source_gradient=np.asarray(g0).tolist(),
                             candidate_value=float(v),candidate_gradient=np.asarray(g).tolist(),candidate_forward_slope=own.tolist(),
                             value_error_ratio=float(rv),source_gradient_error_ratio=rg,self_gradient_error_ratio=ro))
        if not data or len(data)>20 or len({tuple(r["x"]) for r in data})!=len(data):
            raise ValueError("invalid probe allocation")
        def first(predicate):
            return next((i for i,d in enumerate(data) if predicate(d)),None)
        fw=first(lambda d:d["value_error_ratio"]>1)
        sw=first(lambda d:d["value_error_ratio"]<=1 and d["source_gradient_error_ratio"]>1)
        own=first(lambda d:d["self_gradient_error_ratio"]>1)
        flagged=fw is not None or sw is not None
        patch=m.propose_repair(row) if flagged else None
        return dict(id=row["id"],status="flag" if flagged else "no_flag",probes=data,patch=patch,
                    forward_witness=fw,silent_witness=sw,own_gradient_witness=own,implementation=m.__name__)
    except Exception as exc:
        return dict(id=row["id"],status="abstain",reason=f"{type(exc).__name__}: {exc}",probes=data)


def run(workers):
    inputs=[json.loads(l) for l in BLIND.read_text(encoding="utf8").splitlines()]
    fingerprints={n:digest(HERE/n) for n in IMPLEMENTATION}
    with ProcessPoolExecutor(workers,initializer=audit_worker) as pool:
        predictions=list(pool.map(predict,inputs))
    if fingerprints!={n:digest(HERE/n) for n in IMPLEMENTATION}:
        raise RuntimeError("Prediction code changed during execution")
    dump(OUT/"predictions.jsonl",predictions,lines=True)
    receipt=dict(blind_sha256=digest(BLIND),implementation=fingerprints,case_count=len(inputs),
                 predictions_sha256=digest(OUT/"predictions.jsonl"),points=sum(len(p["probes"]) for p in predictions),
                 status={s:sum(p["status"]==s for p in predictions) for s in sorted({p["status"] for p in predictions})})
    dump(OUT/"prediction_receipt.json",receipt)
    print(receipt["status"],receipt["points"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    run(parser.parse_args().workers)
