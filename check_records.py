"""Check packaged file integrity and reproduce headline counts using Python's standard library."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import math

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "production_corpus/output"
INDEPENDENT = ROOT / "independent_evaluation/output"
TORCH = ROOT / "third_party_evaluation/output"


def rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_matched_sources(cases, evidence):
    """Count exact inputs observed under failing and agreement-labeled pipelines."""
    cases_by_pair = {case["pair_id"]: case for case in cases}
    passing_inputs = set()
    failing_pairs_by_input = defaultdict(set)
    for observation in evidence:
        if observation["cohort"] != "principal":
            continue
        case = cases_by_pair[observation["pair_id"]]
        parameters = case["source_contract"]["parameters"]
        coordinates = tuple(observation["assignment"][name] for name in parameters)
        key = (case["source_hash"], coordinates)
        if case["verdict"] == "agreement_at_tested_points" and observation["label"] == "preserved":
            passing_inputs.add(key)
        elif case["verdict"] == "verified_mismatch" and observation["label"] in (
            "silent_gradient_mismatch", "forward_mismatch"
        ):
            failing_pairs_by_input[key].add(case["pair_id"])

    matched_inputs = passing_inputs.intersection(failing_pairs_by_input)
    matched_sources = {source_hash for source_hash, _ in matched_inputs}
    matched_pairs = set().union(*(failing_pairs_by_input[key] for key in matched_inputs))
    groups = {cases_by_pair[pair]["root_cause_group"] for pair in matched_pairs}
    assert len(matched_sources) == 35 and len(matched_inputs) == 456
    assert len(matched_pairs) == 36 and len(groups) == 7
    print(f"{len(matched_inputs)} identical source/assignment combinations passed one pipeline")
    print(f"and failed another across {len(matched_sources)} sources, {len(matched_pairs)} affected pairs and {len(groups)} rule or issue groups.")


def check_stencil(claims, source, pytorch):
    summary = json.loads((TORCH / "stencil.json").read_text(encoding="utf8"))
    points = rows(TORCH / "stencil_points.jsonl")
    assert len(points) == len({(p["id"], p["slot"]) for p in points}) == 2978
    calls, flags = Counter(), Counter()
    totals = [Counter() for _ in range(3)]
    for p in points:
        bid, i = p["id"], p["slot"] - 1
        py = pytorch[bid]["points"][i]
        ref = source[bid]["probes"][i]
        assert py["status"] in ("flag", "pass") and p["x"] == py["x"] == ref["x"]
        assert p["torch"] == py["status"]
        base = py["status"] == "flag" or ref["value_error_ratio"] > 1
        near = p["max_neighbor_value_gap"] > 1e-10
        gradient = ref["source_gradient_error_ratio"] > 1
        assert p["combined"] == base and p["neighbor_value"] == near
        assert p["extended"] == (base or near) == p["source_checker"] == gradient
        assert p["two_point_source_gradient"] == p["source_gradient"] == gradient
        flags[base, near, gradient] += 1
        assert p["counts"]["extra_source_values"] == 2 * len(p["x"])
        calls.update(p["counts"])
        for total, rep in zip(totals, p["timings"], strict=True):
            total.update(rep["seconds"])
    assert flags == {(False,False,False):2286, (True,False,True):640,
                     (True,True,True):48, (False,True,True):4}
    calls["excluded"] = 342
    assert calls == summary["counts"] and calls["extra_source_values"] == 13804
    assert calls["combined_candidate_forward_callbacks"] == 19120
    assert calls["combined_candidate_gradient_callbacks"] == 10632
    assert calls["source_checker_joint_candidate_calls"] == 2978
    assert calls["source_checker_primitive_source_values"] == 30046
    assert calls["source_checker_analytic_value_gradient_calls"] == 108
    for method, n in [("combined",688), ("extended",692), ("source_checker",692),
                      ("two_point_source_gradient",692)]:
        selected = [p for p in points if p[method]]
        assert len(selected) == n == summary["methods"][method]["flagged"]
        assert {p["id"] for p in selected} == claims
    assert totals == summary["seconds_by_repetition"]
    for name, value in summary["seconds"].items():
        assert math.isclose(median(t[name] for t in totals), value)
    stress = json.loads((TORCH / "sensitivity.json").read_text(encoding="utf8"))
    assert [r["settings"]["eps"] for r in stress["runs"]] == [1e-6, 1e-5]
    assert [r["combined_pass"] for r in stress["runs"]] == [True, False]
    assert not stress["source_gradient_pass"] and all(r["gradcheck_pass"] for r in stress["runs"])
    print("Center comparison 688/692. Extended and source comparisons 692/692. "
          "Verified 13,804 extra source values and three timing repetitions.")


def check_maintenance(blind, judged):
    root = ROOT / "repair_validation/output"
    direct = json.loads((root / "source_only.json").read_text(encoding="utf8"))
    data = json.loads((root / "maintenance.json").read_text(encoding="utf8"))
    archived = {r["blind_id"]:r["repair"]["checks"] for r in judged if r["repair"]}
    assert set(direct["cases"]) == set(archived)
    for bid, entry in direct["cases"].items():
        assert entry["inputs"] == [p["x"] for p in archived[bid]]
        assert entry["labels"] == ["agreement"] * 17
    cases = data["cases_detail"]
    expected = {r["id"] for r in blind if isinstance(r["candidate"], dict)
                and (r["candidate"].get("coordinates") is not None or
                     "coordinate_stages_in_application_order" in r["candidate"])}
    assert len(cases) == len(expected) == 61 and {r["id"] for r in cases} == expected
    for case in cases:
        bid = case["id"]
        assert case["affected"] == (bid in archived)
        if case["affected"]:
            assert case["points"] == [p["x"] for p in archived[bid]]
        else:
            assert len(case["points"]) == 20
        for t in case["trials"].values():
            assert len(t["outcomes"]) == len(case["points"]) and t["passed_all"] == all(t["outcomes"])
            assert t["changed"] == (t["edit"] != "unchanged" and t["edit"]["matrix"] != case["original_matrix"])
    affected = [r for r in cases if r["affected"]]
    assert len(affected) == 23 and len({r["group"] for r in affected}) == 4
    assert sum(len(r["original_matrix"]) == 1 and r["trials"]["fit_one_witness"]["passed_all"]
               for r in affected) == 6
    for name, expected in {"unchanged":(0,15,0,0), "fit_one_witness":(23,151,9,0),
                           "chain_on_failure":(23,368,23,0), "always_chain":(23,368,23,1)}.items():
        a = [r["trials"][name] for r in affected]
        c = [r["trials"][name] for r in cases if not r["affected"]]
        result = (sum(t["outcomes"][0] for t in a), sum(sum(t["outcomes"][1:]) for t in a),
                  sum(t["passed_all"] for t in a), sum(t["changed"] for t in c))
        assert result == expected and all(t["passed_all"] for t in c)
        assert data["summary"][name] == dict(zip(("witness_passes","follow_up_passes",
            "complete_repairs","controls_changed","controls_passing"), (*result,38), strict=True))
    print("Source-only replacement 799/799. Constrained task 23 affected, 38 controls. "
          "Complete repairs 9/23 from one witness and 23/23 by the chain rule.")


def check_pilot():
    folder = ROOT / "agent_trial/output"
    pilot = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    audit = json.loads((folder / "diagnosis_audit.json").read_text(encoding="utf8"))
    assert set(pilot) == set("PRQS")
    for name, record in pilot.items():
        c, f = record["counts"], record["features"]
        assert c["controls_edited"] == 0 and c["controls"] == 119
        assert c["correct_site"] == c["all_tests_passed_by_repair"] == c["affected"] == 47
        assert c["fresh_inputs_passed_by_edits"] == 752
        assert audit["totals"][name]["strict_specific"] == (23 if name in "PR" else 22)
        for key, count, kept in (("affine coordinates and ordered tape transforms",23,23),
                                 ("trainable Pauli exponential",9,0), ("controlled fused block",1,int(name=="Q"))):
            assert f[key] == {"cases":count,"successful_repairs_with_observed_feature":kept}
    print("Four-session pilot summaries, observed features and explanation counts verified.")


def check():
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf8"))
    for name, expected in manifest.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Packaged file changed: {name}")
    print(f"Integrity verified for {len(manifest)} files.")
    cases = rows(DATA / "cases.jsonl")
    blind = rows(DATA / "blind/cases.jsonl")
    source = {r["id"]: r for r in rows(INDEPENDENT / "predictions.jsonl")}
    pytorch = {r["id"]: r for r in rows(TORCH / "blind_predictions.jsonl")}
    judged = rows(INDEPENDENT / "adjudications.jsonl")
    labels = {r["blind_id"]: r["release_verdict"] for r in judged}
    ids = {r["id"] for r in blind}
    assert set(source) == set(pytorch) == set(labels) == ids
    assert len(blind) == len(ids) == 166
    assert len(cases) == len(judged) == len({r["pair_id"] for r in judged}) == 179
    assert len({r["source_hash"] for r in cases}) == 113
    check_matched_sources(cases, rows(DATA / "evidence.jsonl"))
    cells, flags, affected = Counter(), Counter(), Counter(labels.values())
    skips = 0
    for bid, py in pytorch.items():
        found = set()
        assert len(py["points"]) == len(source[bid]["probes"]) == 20
        for probe, ref in zip(py["points"], source[bid]["probes"], strict=True):
            assert probe["x"] == ref["x"]
            if probe["status"] == "outside_stencil":
                skips += 1
                continue
            assert probe["status"] in ("flag", "pass")
            torch_flag = probe["status"] == "flag"
            forward = ref["value_error_ratio"] > 1
            gradient = ref["source_gradient_error_ratio"] > 1
            cells[torch_flag, forward, gradient] += 1
            if torch_flag:
                found.add("torch")
            if torch_flag or forward:
                found.add("either")
            if gradient:
                found.add("source_gradient")
        flags.update((method, labels[bid]) for method in found)
    assert affected == {"agreement_at_tested_points": 119, "verified_mismatch": 47}
    assert flags == {("torch", "verified_mismatch"): 44, ("either", "verified_mismatch"): 47,
                     ("source_gradient", "verified_mismatch"): 47}
    assert skips == 342 and cells == {(False, False, False): 2286, (True, False, True): 640,
                                     (False, True, True): 48, (False, False, True): 4}
    print("179 pairs, 113 sources, 166 visible cases. PyTorch 44/47, PyTorch or source value 47/47.")
    print("Both comparisons flagged 0/119 controls. 2,978 eligible probes, 342 skips, 4 residual witnesses.")
    repairs = [r["repair"]["checks"] for r in judged if r["repair"]]
    assert len(repairs) == 47
    by_kind, confirmed = Counter(), Counter()
    fresh_failures = 0
    for checks in repairs:
        assert len(checks) == 17 and checks[0]["kind"] == "predicted_witness"
        assert all(c["label"] == "agreement" for c in checks)
        assert checks[0]["original_label"] != "agreement"
        fresh_failures += any(c["original_label"] != "agreement" for c in checks[1:])
        for c in checks[1:]:
            by_kind[c["kind"]] += 1
            if c["original_label"] != "agreement":
                confirmed[c["kind"]] += 1
    assert by_kind == {"interior": 376, "near_witness": 94, "rule_probe": 282}
    assert confirmed == {"interior": 336, "near_witness": 90, "rule_probe": 234}
    assert fresh_failures == 45
    followup = json.loads((INDEPENDENT / "verification.json").read_text(encoding="utf8"))
    rare = next(x for x in followup["additional_rare_trigger_checks"] if x["mechanism"] == "angle_interning")
    assert rare["unpatched_labels"] == {"silent_gradient_mismatch": 8}
    assert rare["patched_labels"] == {"agreement": 8}
    print("47/47 patches passed each witness and sixteen fresh tests. 45 originals failed anew.")
    print("660/752 primary fresh tests failed before and passed after repair.")
    print("Uniform interior inputs 336/376, near the witness 90/94, mixed sampler 234/282.")
    print("Eight targeted tests distinguish one further case.")
    check_stencil({bid for bid in ids if labels[bid] == "verified_mismatch"}, source, pytorch)
    check_maintenance(blind, judged)
    check_pilot()


if __name__ == "__main__":
    check()
