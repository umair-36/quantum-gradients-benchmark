"""Aggregate paired cases; verify retained coordinates and operators in execution traces."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "common"))
import mapped


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def retention(case, challenge, row):
    mechanism = row["mechanism"]
    traces = row["trace"]
    if mechanism in ("mapped_scale","mapped_order","mapped_sign","two_stage_cotangent_order"):
        cfg = case["candidate"]
        mat, bias = mapped._coordinates(cfg, case["source"]["parameters"])
        x = np.asarray(challenge["points"][1]["x"])
        expected = mat @ x + bias
        order = cfg.get("tape_transforms_in_order", cfg.get("transforms_in_order"))
        # Adjoint expansion is vacuous for this primitive input grammar.
        pipeline = [f"<{step}()>" for step in order if step != "adjoint_expansion"]
        matches = any(t["transforms"] == pipeline and len(t["coordinates"]) == len(x)
                      and np.allclose(t["coordinates"], expected, rtol=1e-12, atol=1e-12) for t in traces)
        return "affine coordinates and ordered tape transforms", bool(matches)
    if mechanism == "pennylane#10533":
        return "trainable Pauli exponential", any("Exp" in t["operations"] for t in traces)
    if mechanism == "pennylane#10172":
        # This installed fusion of H emits a phase operation in the controlled block.
        return "controlled fused block", any("C(GlobalPhase)" in t["operations"] for t in traces)
    return None, None


def main():
    cases = {r["id"]: r for r in map(json.loads, (HERE / "packets/basic.jsonl").read_bytes().splitlines())}
    challenges = {r["id"]: r for r in json.loads((HERE / "output/challenges.json").read_text())}
    summary, casewise = {}, {}
    for name in ("P","R","Q","S"):
        rows = json.loads((HERE / f"output/{name}.json").read_text())["results"]
        counters = Counter()
        features = {}
        for row in rows:
            cid = row["id"]
            group, retained = retention(cases[cid], challenges[cid], row)
            if group:
                counts = features.setdefault(group, {"cases": 0, "successful_repairs_with_observed_feature": 0})
                counts["cases"] += 1
                counts["successful_repairs_with_observed_feature"] += int(retained and row["repair_success"])
            if row["affected"]:
                counters["affected"] += 1
                counters["correct_site"] += row["site_matches"]
                counters["all_tests_passed_by_repair"] += row["repair_success"]
                counters["fresh_inputs_passed_by_edits"] += sum(r["label"] == "agreement" for r in row["checks"][1:]) if row["edited"] else 0
            else:
                counters["controls"] += 1
                counters["controls_edited"] += row["edited"]
                counters["controls_with_test_failure"] += not row["all_points_pass"]
            counters["abstentions"] += row["site"] == "abstain"
            casewise.setdefault(cid, {})[name] = {"site": row["site"], "site_matches": row["site_matches"],
                                                  "edited":row["edited"], "repair_success":row["repair_success"],
                                                  "traced_feature":group, "observed":retained}
        summary[name] = {"counts":dict(counters), "features":features}
    write_json(HERE / "output/paired.json", casewise)
    write_json(HERE / "output/summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
