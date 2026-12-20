"""Compare fixed detectors on identical recorded blind probes, after predictions exist.

All joins to solutions are retrospective. This script neither generates probes nor
executes or alters any candidate, checker, prediction, or benchmark solution.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
RELEASE = HERE.parent / "production_corpus" / "output"
METHODS = ("source_value", "candidate_self_gradient", "source_value_or_candidate_self_gradient",
           "original_source_gradient", "source_value_or_original_source_gradient")


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bit(probe, method):
    value = probe["value_error_ratio"] > 1
    own = probe["self_gradient_error_ratio"] > 1
    gradient = probe["source_gradient_error_ratio"] > 1
    return {"source_value":value, "candidate_self_gradient":own,
            "source_value_or_candidate_self_gradient":value or own,
            "original_source_gradient":gradient, "source_value_or_original_source_gradient":value or gradient}[method]


def full_space_warning(row):
    c = row["candidate"]
    if not isinstance(c,dict) or "coordinate_stages_in_application_order" not in c:
        return None
    n = len(row["source"]["parameters"])
    a = np.eye(n,dtype=int).astype(object)
    for stage in c["coordinate_stages_in_application_order"]:
        b = np.array([[Fraction(str(u)) for u in s] for s in stage["matrix"]],dtype=object)
        a = b @ a
    returned = np.array([[Fraction(str(u)) for u in s] for s in c["returned_gradient_left_multiplier"]],dtype=object)
    return not np.array_equal(returned,a.T)


def assess(items, method):
    counts = Counter(dict.fromkeys(("witnessed_flag","witnessed_missed","scoped_agreement_flag",
                                    "scoped_agreement_no_flag","abstain_witnessed","abstain_agreement"),0))
    listed = defaultdict(list)
    for blind_id, cfg, pred, row in items:
        witnessed = cfg["verdict"]=="verified_mismatch"
        if cfg["verdict"] not in {"verified_mismatch","agreement_at_tested_points"}:
            raise ValueError("baseline expects binary archived verdict for the analyzed cohort")
        if method=="full_space_matrix_warning":
            flag=full_space_warning(row)
        elif pred["status"] in {"no_flag","flag"}:
            flag=any(bit(probe,method) for probe in pred["probes"])
        else:
            flag=None
        if flag is None:
            key="abstain_witnessed" if witnessed else "abstain_agreement"
        elif witnessed:
            key="witnessed_flag" if flag else "witnessed_missed"
        else:
            key="scoped_agreement_flag" if flag else "scoped_agreement_no_flag"
        counts[key]+=1
        if key in {"witnessed_missed","scoped_agreement_flag"}:
            listed[key].append(blind_id)
    return {"counts":dict(counts),"disagreement_blind_ids":{k:sorted(set(v)) for k,v in listed.items()}}


def select_fusion(items):
    chosen = [(bid,cfg,pred) for bid,cfg,pred,_ in items if cfg["root_cause_group"]=="pennylane#10172"]
    if len(chosen)!=1:
        raise ValueError("expected one public controlled-fusion case")
    bid,cfg,pred=chosen[0]
    probes=pred["probes"]
    def summary(p):
        return {k:p[k] for k in ("x","source_value","candidate_value","source_gradient","candidate_gradient",
                                 "candidate_forward_slope","value_error_ratio","source_gradient_error_ratio","self_gradient_error_ratio")}
    passing_value = [p for p in probes if p["value_error_ratio"]<=1]
    silent = [p for p in passing_value if p["source_gradient_error_ratio"]>1]
    different_value = [p for p in probes if p["value_error_ratio"]>1]
    representative = min(silent,key=lambda p:abs(p["x"][0]),default=None)
    return {"blind_id":bid,"pair_id":cfg["pair_id"],"tested":len(probes),
            "source_and_candidate_values_disagree":len(different_value),
            "same_value_wrong_source_gradient":len(silent),
            "same_value_wrong_source_gradient_self_slope_also_flags":sum(p["self_gradient_error_ratio"]>1 for p in silent),
            "candidate_self_slope_flags_any_value":sum(p["self_gradient_error_ratio"]>1 for p in probes),
            "representative_silent_probe":summary(representative) if representative else None,
            "representative_forward_mismatch":summary(different_value[0]) if different_value else None}


def assemble():
    receipt=json.loads((OUT/"prediction_receipt.json").read_text(encoding="utf-8"))
    prediction_path=OUT/"predictions.jsonl"
    blind_path=RELEASE/"blind/cases.jsonl"
    if sha(prediction_path)!=receipt["predictions_sha256"] or sha(blind_path)!=receipt["blind_sha256"]:
        raise ValueError("prediction receipt mismatch")
    preds={p["id"]:p for p in read_rows(prediction_path)}
    blind={p["id"]:p for p in read_rows(blind_path)}
    cases={p["pair_id"]:p for p in read_rows(RELEASE/"cases.jsonl")}
    sols=read_rows(RELEASE/"solutions/answers.jsonl")
    if len(preds)!=receipt["case_count"] or set(preds)!=set(blind):
        raise ValueError("incomplete blind prediction index")
    if Counter(p["status"] for p in preds.values())!=Counter(receipt["status"]):
        raise ValueError("receipt status counts disagree with predictions")
    if any(p.get("reason","").startswith("PermissionError:") for p in preds.values()):
        raise ValueError("infrastructure-denied predictions are not a valid experiment")
    groups=defaultdict(list)
    for s in sols:
        bid=s["blind_id"]
        cfg=cases[s["pair_id"]]
        groups[bid].append((bid,cfg,preds[bid],blind[bid]))
    if set(groups)!=set(blind) or sorted(s["pair_id"] for s in sols)!=sorted(cases):
        raise ValueError("blind/solution join coverage mismatch")
    unique=[]
    for items in groups.values():
        if len({(c["verdict"],c["split"],c["study"]) for _,c,_,_ in items})!=1:
            raise ValueError("published verdicts/partitions disagree within a visible contract")
        unique.append(items[0])
    result={"prediction_sha256":receipt["predictions_sha256"],"scope":"Post-prediction comparisons against archived witnessed mismatches and evidence-scoped agreements. Every dynamic method uses exactly the same probes, values, and tolerances. Self-gradient finite differences re-execute the candidate at each stencil offset and can cross a point-dependent construction branch.",
            "units":{}}
    for name,items in (("unique_blind",unique),("linked_canonical",[i for g in groups.values() for i in g])):
        units={}
        for cohort,subset in (("all",items),("fresh_production",[r for r in items if r[1]["study"]=="program_production"]),
                              ("prospective_held_out",[r for r in items if r[1]["split"]=="held_out"])):
            methods=list(METHODS)
            if cohort!="all":
                methods.append("full_space_matrix_warning")
            units[cohort]=dict(size=len(subset),methods={m:assess(subset,m) for m in methods})
        result["units"][name]=units
    witnessed_by_mechanism=defaultdict(list)
    for item in unique:
        cfg=item[1]
        if cfg["verdict"]=="verified_mismatch":
            witnessed_by_mechanism[cfg["root_cause_group"]].append(item)
    result["unique_witnessed_by_mechanism"]={m:dict(witnessed=len(rs),
        flagged={algorithm:assess(rs,algorithm)["counts"]["witnessed_flag"] for algorithm in METHODS})
        for m,rs in sorted(witnessed_by_mechanism.items())}
    result["controlled_fusion"]=select_fusion(unique)
    # This archived mathematical certificate is consulted only to interpret warnings post hoc.
    audit=json.loads((RELEASE/"control_audit.json").read_text(encoding="utf-8"))
    masked={p["pair_id"] for p in audit["pairs"] if p["classification"]=="varying_readout_masks_nonidentity_pullback"}
    result["certified_masked_controls"]=[{"blind_id":b,"pair_id":p["pair_id"],
        "full_space_warning":full_space_warning(r),"original_source_detector":pred["status"],
        "source_family":p["source_family"]} for g in groups.values() for b,p,pred,r in g if p["pair_id"] in masked]
    return result


if __name__=="__main__":
    report=assemble()
    target=OUT/"baselines.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(target)
    print({k:r["counts"] for k,r in report["units"]["unique_blind"]["all"]["methods"].items()})
