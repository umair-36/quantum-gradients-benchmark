"""Recompute the hidden references and independently validate the common executors."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import sys
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE / "common"), str(ROOT), str(ROOT / "quantum_gradient_corpus/src")]
import gates
import mapped
from independent_evaluation import authority
from independent_evaluation.grade import numerical
from agent_trial.prepare import rows

SITES = {
    "mapped_scale": ["coordinate_conversion"], "mapped_sign": ["coordinate_conversion"],
    "mapped_order": ["coordinate_conversion"], "two_stage_cotangent_order": ["coordinate_conversion"],
    "detach_repeated_angle": ["parameter_binding"], "snap_zero_rx": ["gate_emission"],
    "angle_interning": ["operand_sharing"], "constant_synthesis": ["angle_synthesis"],
    "axis_fusion": ["rotation_fusion"], "target_phase_motion": ["phase_motion"],
    "occurrence_cache": ["shift_evaluation"], "shared_shift": ["shift_evaluation"],
    "clipped_shift": ["shift_evaluation"], "bilinear_state": ["state_contraction"],
    "pennylane#10533": ["differentiation_backend", "operator_construction"],
    "pennylane#10535": ["differentiation_backend", "operator_construction"],
    "pennylane#10172": ["rotation_fusion", "operator_construction"],
}


def token(bid):
    return "T" + hashlib.sha256(("agent-trial-v1:" + bid).encode()).hexdigest()[:10]


def index(path, key):
    return {r[key]: r for r in rows(path)}


def produce():
    cases = index("production_corpus/output/blind/cases.jsonl", "id")
    pairs = index("production_corpus/output/cases.jsonl", "pair_id")
    assessments = rows("independent_evaluation/output/adjudications.jsonl")
    grouped = defaultdict(list)
    for a in assessments:
        grouped[a["blind_id"]].append(a)
    packet = index("agent_trial/packets/basic.jsonl", "id")
    withheld = []
    for bid, case in cases.items():
        records = grouped[bid]
        affected = next((r for r in records if r["repair"] is not None), None)
        record = affected or records[0]
        pair = pairs[record["pair_id"]]
        cid = token(bid)
        tol = case["execution"]["tolerances"]
        if affected:
            points = [(q["kind"], q["x"]) for q in record["repair"]["checks"]]
        else:
            names = case["source"]["parameters"]
            lo, hi = np.asarray([case["source"]["domains"][n] for n in names]).T
            rng = np.random.default_rng(int(cid[1:], 16))
            points = [("visible_probe", packet[cid]["observations"][0]["x"])]
            points.extend(("new_interior", rng.uniform(lo, hi).tolist()) for _ in range(2))
        common = mapped if isinstance(case["candidate"], dict) and any(
            k in case["candidate"] for k in ("coordinates","coordinate_stages_in_application_order")
        ) else gates
        checks = []
        agreement = None
        for kind, x in points:
            ref = authority.truth(pair, x)
            orig = authority.original(pair, x)
            if agreement is None:
                observed = common.candidate(case, x)
                agreement = numerical(orig, observed, tol)
                if agreement["label"] != "agreement":
                    raise ValueError((cid, "common differs from release", agreement))
            checks.append({"kind": kind, "x": x, "value": float(ref[0]),
                           "gradient": np.asarray(ref[1]).tolist(),
                           "original": numerical(ref, orig, tol)["label"]})
        mech = record["mechanism"] if affected else None
        withheld.append({"id": cid, "blind_id": bid, "affected": bool(affected), "mechanism": mech,
                         "sites": SITES[mech] if affected else ["unchanged"], "points": checks,
                         "common_value_difference": agreement["value_error"],
                         "common_gradient_difference": agreement["gradient_error"]})
    assert len(withheld) == 166 and sum(r["affected"] for r in withheld) == 47
    return withheld


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=HERE / "output/challenges.json")
    out = args.parse_args().output
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(produce(), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8")
