"""Post-prediction adjudication against released executables and disjoint repair challenges."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import blind_run, probes

ROOT, OUT = blind_run.ROOT, blind_run.OUT
RELEASE=ROOT/"production_corpus/output"


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]


def numerical(ref, observed, tol):
    sv,sg=ref
    cv,cg=observed
    sg,cg=np.atleast_1d(sg).astype(float),np.atleast_1d(cg).astype(float)
    if sg.shape!=cg.shape or not (np.isfinite(sv) and np.isfinite(cv) and np.all(np.isfinite(sg)) and np.all(np.isfinite(cg))):
        raise ArithmeticError("Invalid oracle or candidate result")
    ve=abs(sv-cv); ge=float(np.max(np.abs(sg-cg)))
    fr,gr=blind_run.deltas(float(sv),float(cv),sg,cg,tol)
    label="forward_mismatch" if fr>1 else ("silent_gradient_mismatch" if gr>1 else "agreement")
    return dict(label=label,value_error=float(ve),gradient_error=ge,
                source_value=float(sv),source_gradient=sg.tolist(),returned_value=float(cv),returned_gradient=cg.tolist())


def point_key(x):
    return tuple(round(float(v),11) for v in x)


def assignments(obj):
    if isinstance(obj,dict):
        if isinstance(obj.get("assignment"),dict):
            yield obj["assignment"]
        for v in obj.values():
            yield from assignments(v)
    elif isinstance(obj,list):
        for v in obj:
            yield from assignments(v)


def excluded_points(cases,predictions,bindings):
    by_source=defaultdict(set)
    def add(src,pt):
        names=src["source_contract"]["parameters"]
        if set(pt)==set(names):
            by_source[src["source_hash"]].add(point_key(pt[p] for p in names))
    for e in lines(RELEASE/"evidence.jsonl"):
        add(cases[e["pair_id"]],e["assignment"])
    for e in lines(RELEASE/"historical_neighborhoods.jsonl"):
        for pt in assignments(e):
            add(cases[e["pair_id"]],pt)
    ctrl=json.loads((RELEASE/"control_audit.json").read_text(encoding="utf8"))
    for e in ctrl["pairs"]:
        for pt in assignments(e):
            add(cases[e["pair_id"]],pt)
    extra=json.loads((RELEASE/"map_repair.json").read_text(encoding="utf8"))
    for p in cases.values():
        for pt in assignments(p.get("provenance",{})):
            add(p,pt)
        if p.get("root_cause_group")=="mapped_scale":
            for pt in assignments(extra):
                add(p,pt)
    for bid,pairs in bindings.items():
        for pid in pairs:
            by_source[cases[pid]["source_hash"]].update(point_key(r["x"]) for r in predictions[bid]["probes"])
    return by_source


def fresh(row, witness, excluded):
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("repair-v1"+row["id"]).encode()).digest()[:8],"big"))
    names=row["source"]["parameters"]
    box=np.array([row["source"]["domains"][p] for p in names])
    lo,hi=box[:,0],box[:,1]
    points=[]
    seen=set(excluded)
    def add(kind,x):
        key=point_key(x)
        if key not in seen and np.all(x>=lo) and np.all(x<=hi):
            points.append((kind,x));seen.add(key)
    while len(points)<8:
        add("interior",rng.uniform(lo,hi))
    x=np.asarray(witness,dtype=float)
    for j in rng.permutation(len(x)):
        for s in (-1,1):
            y=x.copy()
            y[j]+=s*1.73e-5*(hi[j]-lo[j])
            add("near_witness",y)
            if len(points)==10: break
        if len(points)==10: break
    for i in range(4):
        for y in probes.points(row,salt=f"repair-challenge-{i}",count=20)[3:13]:
            add("rule_probe",y)
            if len(points)==16: return points
    while len(points)<16:
        add("interior_fill",rng.uniform(lo,hi))
    return points


def adjudicate(job):
    from . import authority
    row,pr,p,excluded=job
    tol=row["execution"]["tolerances"]
    verified=[]
    reconstructed_max=[0.,0.]
    verified_labels=Counter()
    for i,proposal in enumerate(pr["probes"]):
        x=proposal["x"]
        ref=authority.truth(p,x)
        observed=authority.original(p,x)
        real=numerical(ref,observed,tol)
        dv=abs(real["returned_value"]-proposal["candidate_value"])
        dg=float(max(abs(np.array(real["returned_gradient"])-proposal["candidate_gradient"])))
        reconstructed_max=[max(reconstructed_max[0],dv),max(reconstructed_max[1],dg)]
        verified_labels[real["label"]]+=1
        if real["label"]!="agreement" or proposal["value_error_ratio"]>1 or proposal["source_gradient_error_ratio"]>1:
            verified.append(dict(index=i,x=x, **real,
                                 predicted_mismatch=proposal["value_error_ratio"]>1 or proposal["source_gradient_error_ratio"]>1))
    actual_witness=next((v for v in verified if v["predicted_mismatch"] and v["label"]=="silent_gradient_mismatch"),None)
    if actual_witness is None:
        actual_witness=next((v for v in verified if v["predicted_mismatch"] and v["label"]!="agreement"),None)
    result=dict(blind_id=row["id"],pair_id=p["pair_id"],split=p["split"],family=p["source_family"],study=p["study"],
                release_verdict=p["verdict"],mechanism=p["root_cause_group"],defect_origin=p["defect_origin"],
                decision=pr["status"],release_probe_labels=dict(verified_labels),
                max_candidate_reconstruction_deviation=reconstructed_max,
                confirmed_witness=actual_witness,discrepant_probes=verified,repair=None)
    if pr.get("patch") is None: return result
    # Challenge the actual predicted witness independently of how it scores.
    ix=pr["silent_witness"] if pr["silent_witness"] is not None else pr["forward_witness"]
    witness=pr["probes"][ix]["x"]
    challenge=[("predicted_witness",witness),*fresh(row,witness,excluded)]
    repair_checks=[]
    scope=mode=None
    for kind,x in challenge:
        ref=authority.truth(p,x)
        original=numerical(ref,authority.original(p,x),tol)
        v,g,mode,scope=authority.repaired(p,row,pr["patch"],x)
        after=numerical(ref,(v,g),tol)
        repair_checks.append(dict(kind=kind,x=list(map(float,x)),original_label=original["label"],**after))
    fr=repair_checks[1:]
    result["repair"]=dict(mode=mode,scope=scope,checks=repair_checks,
        passes_witness=repair_checks[0]["label"]=="agreement",passes_fresh=all(q["label"]=="agreement" for q in fr),
        fresh_original_failures=sum(q["original_label"]!="agreement" for q in fr))
    return result


def summarize(records):
    groups=defaultdict(list)
    for r in records: groups[r["blind_id"]].append(r)
    unique=[]
    for related in groups.values():
        if len({(r["release_verdict"],r["decision"],bool(r["confirmed_witness"])) for r in related})!=1:
            raise ValueError("Different truth or adjudication for visible duplicates")
        unique.append(related[0])
    def counts(rs):
        a=[r for r in rs if r["release_verdict"]=="verified_mismatch"]
        p=[r for r in rs if r["release_verdict"]=="agreement_at_tested_points"]
        assert len(a)+len(p)==len(rs)
        return dict(n=len(rs),archived_affected=len(a),flagged_affected=sum(r["decision"]=="flag" for r in a),
            witness_confirmed_affected=sum(bool(r["confirmed_witness"]) for r in a),
            missed_affected=sum(r["decision"]=="no_flag" for r in a),
            archived_agreements=len(p),flags_on_archived_agreements=sum(r["decision"]=="flag" for r in p),
            new_confirmed_witnesses_on_archived_agreements=sum(bool(r["confirmed_witness"]) for r in p),
            unconfirmed_flags_on_archived_agreements=sum(r["decision"]=="flag" and r["confirmed_witness"] is None for r in p),
            abstained=sum(r["decision"] not in {"flag","no_flag"} for r in rs))
    fixes=[r for r in unique if r["repair"]]
    passing=[r for r in fixes if r["repair"]["passes_witness"] and r["repair"]["passes_fresh"]]
    def fix_counts(rows):
        return dict(proposed=len(rows),passed=sum(x["repair"]["passes_witness"] and x["repair"]["passes_fresh"] for x in rows),
                    exposed_again_before_repair=sum(x["repair"]["fresh_original_failures"]>0 for x in rows))
    mechanisms=sorted({r["mechanism"] for r in records if r["mechanism"]})
    return dict(blind=counts(unique),linked_configurations=counts(records),
        held_out=counts([r for r in unique if r["split"]=="held_out"]),
        fresh_production=counts([r for r in unique if r["study"]=="program_production"]),
        by_mechanism={m:counts([r for r in records if r["mechanism"]==m]) for m in mechanisms},
        repairs={**fix_counts(fixes),"fresh_assignments":sum(len(r["repair"]["checks"])-1 for r in fixes),
                 "modes":dict(Counter(r["repair"]["mode"] for r in passing)),
                 "scopes":dict(Counter(r["repair"]["scope"] for r in passing)),
                 "by_mechanism":{m:fix_counts([r for r in fixes if r["mechanism"]==m]) for m in mechanisms},
                 "no_fresh_exposure":[r["blind_id"] for r in fixes if not r["repair"]["fresh_original_failures"]]},
        false_alarm_ids=[r["blind_id"] for r in unique if r["decision"]=="flag" and r["release_verdict"]=="agreement_at_tested_points" and not r["confirmed_witness"]],
        newly_witnessed_ids=[r["blind_id"] for r in unique if r["release_verdict"]=="agreement_at_tested_points" and r["confirmed_witness"]],
        checked_release_probe_executions=sum(sum(r["release_probe_labels"].values()) for r in records))


def run(workers):
    receipt=json.loads((OUT/"prediction_receipt.json").read_text())
    assert blind_run.digest(OUT/"predictions.jsonl")==receipt["predictions_sha256"]
    assert blind_run.digest(blind_run.BLIND)==receipt["blind_sha256"]
    assert all(blind_run.digest(blind_run.HERE/name)==sha for name,sha in receipt["implementation"].items())
    blind={r["id"]:r for r in lines(blind_run.BLIND)}
    pred={r["id"]:r for r in lines(OUT/"predictions.jsonl")}
    cases={r["pair_id"]:r for r in lines(RELEASE/"cases.jsonl")}
    bindings=defaultdict(list)
    for r in lines(RELEASE/"solutions/answers.jsonl"):
        bindings[r["blind_id"]].append(r["pair_id"])
    assert set(blind)==set(pred)==set(bindings) and {k for v in bindings.values() for k in v}==set(cases)
    exclude=excluded_points(cases,pred,bindings)
    jobs=[(row,pred[bid],cases[pid],exclude[cases[pid]["source_hash"]]) for bid,row in blind.items() for pid in bindings[bid]]
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(adjudicate,jobs))
    blind_run.dump(OUT/"adjudications.jsonl",results,lines=True)
    summary=summarize(results)
    summary["prediction_sha256"]=receipt["predictions_sha256"]
    blind_run.dump(OUT/"results.json",summary)
    print(summary["blind"],summary["repairs"]["proposed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    run(parser.parse_args().workers)
