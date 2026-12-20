"""Validate the grading run; add a separately labeled challenge for rare trigger sets."""
from collections import Counter
from fractions import Fraction
import json
import math
import numpy as np

from . import authority, blind_run, grade
from .grade import OUT, RELEASE, lines, point_key, numerical


def score_high_precision(p,row,patch,x):
    ref=authority.truth(p,x,high_precision=True)
    tol=row["execution"]["tolerances"]
    before=numerical(ref,authority.original(p,x),tol)
    value,grad,_,_=authority.repaired(p,row,patch,x)
    after=numerical(ref,(value,grad),tol)
    return dict(x=list(map(float,x)),original=before,patched=after)


def verify():
    receipt=json.loads((OUT/"prediction_receipt.json").read_text())
    assert receipt["predictions_sha256"]==blind_run.digest(OUT/"predictions.jsonl")
    pred={r["id"]:r for r in lines(OUT/"predictions.jsonl")}
    cases={r["pair_id"]:r for r in lines(RELEASE/"cases.jsonl")}
    rows={r["id"]:r for r in lines(blind_run.BLIND)}
    records=lines(OUT/"adjudications.jsonl")
    bindings={}
    for r in records: bindings.setdefault(r["blind_id"],[]).append(r["pair_id"])
    blocked=grade.excluded_points(cases,pred,bindings)
    primary=[]
    for r in records:
        if not r["repair"]: continue
        row,p,patch=rows[r["blind_id"]],cases[r["pair_id"]],pred[r["blind_id"]]["patch"]
        checks=r["repair"]["checks"]
        new_points={point_key(c["x"]) for c in checks[1:]}
        assert len(new_points)==16 and new_points.isdisjoint(blocked[p["source_hash"]])
        # Revalidate the discovery witness and a fresh point with occurrence shifts at
        # high precision (dedicated independent reference on the three public families).
        fresh=next((c for c in checks[1:] if c["original_label"]!="agreement"),checks[1])
        x0=score_high_precision(p,row,patch,checks[0]["x"])
        x1=score_high_precision(p,row,patch,fresh["x"])
        assert x0["original"]["label"]==checks[0]["original_label"] and x0["original"]["label"]!="agreement"
        assert x1["original"]["label"]==fresh["original_label"]
        assert x0["patched"]["label"]==x1["patched"]["label"]=="agreement"
        primary.append(dict(id=row["id"],witness=x0,fresh=x1))
    further=[]
    for r in records:
        if not r["repair"] or r["repair"]["fresh_original_failures"]: continue
        row,p,patch=rows[r["blind_id"]],cases[r["pair_id"]],pred[r["blind_id"]]["patch"]
        src=row["source"]; names=src["parameters"]
        witness=np.array(r["confirmed_witness"]["x"])
        if r["mechanism"]=="snap_zero_rx":
            g=src["gates"]
            assert len(names)==len(g)==1 and g[0]["op"]=="RX"
            assert g[0]["angle"]=={"coefficients":{names[0]:"1"},"offset_pi":"0","offset_radians":"0"}
            assert row["candidate"]["rx_emission"]=="emit only when evaluated angle != 0" and witness[0]==0
            further.append(dict(id=row["id"],mechanism=r["mechanism"],checks=[],conclusion=
                "The only angle is a, and emission is skipped exactly when a=0. No distinct assignment can reactivate this omission. The original witness exercises the repair."))
            continue
        if r["mechanism"]!="angle_interning":
            raise ValueError("Unexpected case requiring a supplementary challenge")
        # Preserve the integer-turn equalities actually active at the witnessed input
        # while moving the other coordinates. Selection uses only pre-patch geometry.
        forms=[]
        active=[]
        for g in src["gates"]:
            if "angle" not in g: continue
            a=g["angle"]
            c=np.array([float(Fraction(a["coefficients"].get(n,"0"))) for n in names])
            b=math.pi*float(Fraction(a["offset_pi"]))+float(Fraction(a["offset_radians"]))
            for op,d,h in forms:
                diff=c-d
                if op==g["op"] and np.any(diff) and abs(math.remainder(diff@witness+b-h,math.tau))<1e-12:
                    active.append(diff)
            forms.append((g["op"],c,b))
        assert active
        active=np.array(active)
        tangent=np.eye(len(names))-np.linalg.pinv(active)@active
        box=np.array([src["domains"][n] for n in names])
        excluded=blocked[p["source_hash"]]|{point_key(c["x"]) for c in r["repair"]["checks"]}
        tests=[]
        rng=np.random.default_rng(771395)
        for _ in range(500):
            x=witness+tangent@rng.uniform(-1.,1.,len(names))
            if point_key(x) in excluded or np.any(x<box[:,0]) or np.any(x>box[:,1]): continue
            excluded.add(point_key(x))
            tests.append(score_high_precision(p,row,patch,x))
            if len(tests)==8: break
        assert len(tests)==8
        further.append(dict(id=row["id"],mechanism=r["mechanism"],active_coordinate_differences=active.tolist(),
                            checks=tests,unpatched_labels=dict(Counter(c["original"]["label"] for c in tests)),
                            patched_labels=dict(Counter(c["patched"]["label"] for c in tests))))
    result=dict(scope="Post-scoring numerical adjudication. The targeted eight-point challenge is separate from the primary 16-point repair protocol.",
                independent_source_rechecks=primary,additional_rare_trigger_checks=further,
                predictions_sha256=receipt["predictions_sha256"],adjudications_sha256=blind_run.digest(OUT/"adjudications.jsonl"))
    blind_run.dump(OUT/"verification.json",result)
    print(len(primary),"witness/fresh high-precision pairs;",[(r["mechanism"],r.get("unpatched_labels"),r.get("patched_labels")) for r in further])


if __name__=="__main__":
    verify()
