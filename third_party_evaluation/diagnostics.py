"""Post-score pointwise comparison; independently verify the residual silent witnesses."""
from collections import Counter
import json
import numpy as np
from . import run, score
from independent_evaluation import authority
from independent_evaluation.grade import numerical


def compare():
    root,out=run.ROOT,run.OUT
    receipt=score.obj(out/"prediction_receipt.json")
    assert run.sha(out/"blind_predictions.jsonl")==receipt["blind_predictions_sha256"]
    prior_path=root/"independent_evaluation/output/predictions.jsonl"
    assert run.sha(prior_path)==score.obj(out/"summary.json")["prior_predictions_sha256"]
    prior=score.index(score.rows(prior_path),"id")
    blind=score.index(score.rows(run.BLIND),"id")
    linked=score.archived_labels()
    bins=Counter()
    silent=[]
    for r in score.rows(out/"blind_predictions.jsonl"):
        bid=r["id"]
        for p,old in zip(r["points"],prior[bid]["probes"],strict=True):
            if p["status"] not in {"pass","flag"}:
                continue
            assert p["x"]==old["x"]
            f=old["value_error_ratio"]>1
            g=old["source_gradient_error_ratio"]>1
            t=p["status"]=="flag"
            bins[f,g,t]+=1
            if not f and g and not t:
                for case in linked[bid]:
                    x=np.asarray(p["x"])
                    before=numerical(authority.truth(case,x,high_precision=True),authority.original(case,x),
                                     blind[bid]["execution"]["tolerances"])
                    assert before["label"]=="silent_gradient_mismatch"
                    silent.append(dict(id=bid,pair_id=case["pair_id"],mechanism=case["root_cause_group"],
                                       slot=p["slot"],x=p["x"],**before))
    report=dict(scope="Same eligible assignments. Forward and original-gradient decisions from the prior checker, PyTorch decisions from the actual run, residual witnesses independently checked on the published backend.",
                cells=[dict(source_forward_flag=f,source_gradient_flag=g,torch_flag=t,points=n)
                       for (f,g,t),n in sorted(bins.items())],
                confirmed_silent_points_missed_by_gradcheck_and_source_forward=silent)
    run.write(out/"point_comparison.json",report)
    return report


if __name__=="__main__":
    print(compare()["cells"])
