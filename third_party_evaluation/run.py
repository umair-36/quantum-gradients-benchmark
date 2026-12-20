"""Run stock PyTorch gradcheck. This stage never loads the solution or oracle outputs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"output"
BLIND=ROOT/"production_corpus/output/blind/cases.jsonl"
MANIFEST=HERE/"private/execution.jsonl"
SETTINGS=dict(eps=1e-6, atol=1e-5, rtol=1e-3, fast_mode=False, raise_exception=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data,lines=False):
    text=("".join(json.dumps(x,sort_keys=True,allow_nan=False)+"\n" for x in data) if lines
          else json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(text,encoding="utf8")
    tmp.replace(path)


def offline():
    # Fail closed on attempted external IO. Some libraries probe optional config.
    import socket
    del socket
    forbidden=("solutions","evidence.jsonl","historical_evidence.jsonl","fresh_evidence.jsonl",
               "cases.jsonl","summary.json","verification.json","predictions.jsonl",
               "adjudications.jsonl","budget.sqlite3","live_budget.sqlite3",".env")
    blind=os.path.normcase(str(BLIND))
    workspace=os.path.normcase(str(ROOT))+os.sep
    def guard(event,args):
        if event in {"socket.connect","socket.getaddrinfo","socket.sendto"}:
            raise PermissionError("External tool run is offline")
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            p=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if p.startswith(workspace) and p!=blind and any(part in forbidden for part in Path(p).parts):
                raise PermissionError("Grading data unavailable to the gradient checker")
    sys.addaudithook(guard)


@lru_cache(maxsize=1)
def torch_api():
    # Use the project venv for the original candidate stack and its local base
    # interpreter for the already-installed CPU PyTorch distribution.
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name!="torch":
            raise
        sys.path.append(str(Path(sys.base_prefix)/"Lib/site-packages"))
        import torch
    torch.set_num_threads(1)
    err=importlib.import_module("torch.autograd.gradcheck").GradcheckError

    class CandidateScalar(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,endpoint):
            ctx.save_for_backward(x)
            ctx.endpoint=endpoint
            return x.new_tensor(endpoint.value(x.detach().cpu().numpy().copy()))

        @staticmethod
        def backward(ctx,upstream):
            if upstream is None:
                return None,None
            x,=ctx.saved_tensors
            g=ctx.endpoint.gradient(x.detach().cpu().numpy().copy())
            return upstream*x.new_tensor(g),None

    return torch,CandidateScalar,err


class Counted:
    def __init__(self,api):
        self.api=api
        self.forward_calls=self.backward_calls=0
    def value(self,x):
        self.forward_calls+=1
        return self.api.value(x)
    def gradient(self,x):
        self.backward_calls+=1
        return self.api.gradient(x)


def native_check(endpoint,point):
    torch,scalar,mismatch=torch_api()
    x=torch.tensor(point,dtype=torch.float64,requires_grad=True,device="cpu")
    try:
        passed=torch.autograd.gradcheck(lambda v:scalar.apply(v,endpoint),(x,),**SETTINGS)
    except mismatch as exc:
        detail=str(exc)
        # First-order real Jacobian discrepancies are the measured outcome.
        # Preserve any other gradcheck complaint as a separate native diagnostic.
        status="flag" if "Jacobian mismatch" in detail else "error"
        return dict(status=status,reason="Jacobian mismatch" if status=="flag" else type(exc).__name__,detail=detail)
    if not passed:
        raise RuntimeError("Unexpected silent return with raise_exception=True")
    return dict(status="pass")


def fixtures():
    import numpy as np
    class Quadratic:
        def __init__(self,factor):
            self.factor=factor
        def value(self,x):
            return float(x@x)
        def gradient(self,x):
            return self.factor*np.asarray(x)
    out={k:native_check(Quadratic(scale),[0.27,-0.39])["status"] for k,scale in (("correct",2),("wrong",1))}
    if out!={"correct":"pass","wrong":"flag"}: raise RuntimeError(out)
    return out


def check(job):
    import numpy as np
    from independent_evaluation.probes import points
    row,record=job
    bid=row["id"]
    data=[]
    invocation=record["invocation_id"] if record else bid
    locations=points(row,salt="discovery",count=20)
    try:
        if record is None:
            from .callbacks import adapt
            api=adapt(row)
        else:
            from .released import adapt
            api=adapt(row,record)
    except Exception as exc:
        data=[dict(slot=i,x=list(map(float,p)),status="error",reason=type(exc).__name__,detail=str(exc)) for i,p in enumerate(locations,1)]
        return dict(id=bid,invocation_id=invocation,status="unsupported",backend="unavailable",points=data,forward_calls=0,backward_calls=0)
    counted=Counted(api)
    for i,point in enumerate(locations,1):
        x=np.asarray(point,dtype=np.float64)
        p=dict(slot=i,x=x.tolist())
        if np.any(x-SETTINGS["eps"]<api.bounds[:,0]) or np.any(x+SETTINGS["eps"]>api.bounds[:,1]):
            p.update(status="outside_stencil",reason="central stencil outside declared domain")
        else:
            try:
                p.update(native_check(counted,x))
            except Exception as exc:
                p.update(status="error",reason=type(exc).__name__,detail=str(exc))
        data.append(p)
    status=Counter(p["status"] for p in data)
    if status["flag"]: decision="flag"
    elif not status["pass"]: decision="unsupported"
    elif status["error"]: decision="partial"
    else: decision="no_flag"
    return dict(id=bid,invocation_id=invocation,status=decision,backend=api.backend,points=data,
                forward_calls=counted.forward_calls,backward_calls=counted.backward_calls)


def run(workers):
    from importlib.metadata import version
    torch,_,_=torch_api()
    source=Path(inspect.getsourcefile(torch.autograd.gradcheck))
    rows={r["id"]:r for r in map(json.loads,BLIND.read_text(encoding="utf8").splitlines())}
    entries=list(map(json.loads,MANIFEST.read_text(encoding="utf8").splitlines()))
    if {r["blind_id"] for r in entries}!=set(rows) or len(entries)!=179 or len(rows)!=166:
        raise ValueError("Incomplete evaluation inputs")
    tested=fixtures()
    code=[HERE/"PROTOCOL.md",HERE/"run.py",HERE/"callbacks.py",HERE/"released.py",
          ROOT/"independent_evaluation/probes.py",ROOT/"independent_evaluation/checker.py",ROOT/"independent_evaluation/runtime.py"]
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in code}
    results=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=offline) as pool:
        for name,jobs in (("predictions",[(rows[r["blind_id"]],r) for r in entries]),
                          ("blind_predictions",[(r,None) for r in rows.values()])):
            group=list(pool.map(check,jobs))
            results.append(group)
            write(OUT/(name+".jsonl"),group,True)
            print(name,dict(Counter(r["status"] for r in group)),flush=True)
    if hashes!={p.relative_to(ROOT).as_posix():sha(p) for p in code}:
        raise RuntimeError("Inference code changed during execution")
    receipt=dict(tool="torch.autograd.gradcheck",torch_version=str(torch.__version__),
        torch_distribution_version=version("torch"),tool_source_sha256=sha(source),tool_source_file="torch/autograd/gradcheck.py",
        python=sys.version,device="cpu",dtype="float64",arguments=SETTINGS,other_arguments="PyTorch defaults",
        network="Python network audit hooks on all prediction workers",fixtures=tested,bridges_sha256=hashes,
        blind_sha256=sha(BLIND),execution_manifest_sha256=sha(MANIFEST),predictions_sha256=sha(OUT/"predictions.jsonl"),
        blind_predictions_sha256=sha(OUT/"blind_predictions.jsonl"),
        native_calls={key:{k:sum(r[k] for r in group) for k in ("forward_calls","backward_calls")}
                      for key,group in zip(("primary","blind"),results,strict=True)})
    write(OUT/"prediction_receipt.json",receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    run(parser.parse_args().workers)
