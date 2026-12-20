"""Build the two evidence packets from the published blind inputs and tool outputs."""
from pathlib import Path
import json
import hashlib
import random
from collections import defaultdict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rows(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines()]


def main():
    cases = rows("production_corpus/output/blind/cases.jsonl")
    checks = {r["id"]: r for r in rows("third_party_evaluation/output/blind_predictions.jsonl")}
    observations = {r["id"]: r for r in rows("independent_evaluation/output/predictions.jsonl")}
    pairs = {r["pair_id"]: r for r in rows("production_corpus/output/cases.jsonl")}
    bindings, by_pair, by_input = defaultdict(list), defaultdict(list), defaultdict(list)
    for item in rows("production_corpus/output/solutions/answers.jsonl"):
        bindings[item["blind_id"]].append(item["pair_id"])
    for item in rows("production_corpus/output/evidence.jsonl"):
        if item["cohort"] != "principal":
            continue
        pair = pairs[item["pair_id"]]
        key = pair["source_hash"], tuple(item["assignment"][p] for p in pair["source_contract"]["parameters"])
        by_pair[item["pair_id"]].append((key, item))
        by_input[key].append(item)
    random.Random(281947).shuffle(cases)
    files = {"basic": [], "extended": []}
    for case in cases:
        bid = case["id"]
        fields = {**case, "id": "T" + hashlib.sha256(("agent-trial-v1:" + bid).encode()).hexdigest()[:10]}
        basic, extended = [], []
        for p, q in zip(checks[bid]["points"], observations[bid]["probes"], strict=True):
            assert p["x"] == q["x"]
            if p["status"] == "outside_stencil":
                continue
            common = {k: p[k] for k in ("x", "slot", "status", "detail") if k in p}
            common.update(source_value=q["source_value"], candidate_value=q["candidate_value"],
                          forward_flag=q["value_error_ratio"] > 1)
            basic.append(common)
            extended.append({**common, "source_gradient": q["source_gradient"],
                             "reported_gradient": q["candidate_gradient"]})
        def numeric(row):
            return {k: row[k] for k in ("assignment", "expected_value", "expected_gradient", "observed_value", "observed_gradient")}

        examples, contrast = {}, None
        for pid in sorted(bindings[bid]):
            for key, item in by_pair[pid]:
                examples.setdefault(item["label"], numeric(item))
                for other in by_input[key]:
                    if (contrast is None and (item["label"] == "preserved") != (other["label"] == "preserved")
                            and pairs[other["pair_id"]]["blind_candidate"] != case["candidate"]):
                        contrast = {"target": numeric(item), "other": numeric(other),
                                    "other_candidate": pairs[other["pair_id"]]["blind_candidate"]}
        for name, obs in (("basic", basic), ("extended", extended)):
            record = {**fields, "observations": obs}
            if name == "extended":
                record.update(archive_examples=list(examples.values()), same_source_comparison=contrast)
            files[name].append(json.dumps(record, separators=(",", ":"), allow_nan=False))
    for name, lines in files.items():
        (HERE / "packets" / (name + ".jsonl")).write_bytes(("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    main()
