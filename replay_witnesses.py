"""Run real CPU gradcheck and the released evaluators on the four crossing assignments."""
import math

from check_records import DATA, TORCH, rows
import json
import numpy as np
from independent_evaluation import authority
from independent_evaluation.grade import numerical
from third_party_evaluation import released, run


def replay():
    blind = {r["id"]: r for r in rows(DATA / "blind/cases.jsonl")}
    pairs = {r["pair_id"]: r for r in rows(DATA / "cases.jsonl")}
    records = {r["invocation_id"]: r for r in released.build()}
    saved = json.loads((TORCH / "point_comparison.json").read_text(encoding="utf8"))
    witnesses = saved["confirmed_silent_points_missed_by_gradcheck_and_source_forward"]
    assert len(witnesses) == 4 and len({w["pair_id"] for w in witnesses}) == 2
    for witness in witnesses:
        row, pair = blind[witness["id"]], pairs[witness["pair_id"]]
        point = np.array(witness["x"])
        candidate = released.adapt(row, records[released.invocation_id(pair["pair_id"])])
        result = run.native_check(candidate, point)
        assert result["status"] == "pass", (pair["pair_id"], result)
        comparison = numerical(authority.truth(pair, point, high_precision=True),
                               authority.original(pair, point), row["execution"]["tolerances"])
        assert comparison["label"] == "silent_gradient_mismatch"
        for key in ("source_value", "returned_value", "source_gradient", "returned_gradient"):
            np.testing.assert_allclose(comparison[key], witness[key], rtol=0, atol=2e-12)
        t = "pi" if math.isclose(point[0], math.pi) else f"{point[0]:g}"
        print(f"{witness['mechanism']:20}  t={t:2}  source={comparison['source_gradient'][0]:+.8f}"
              f"  returned={comparison['returned_gradient'][0]:+.8f}  gradcheck=pass")


if __name__ == "__main__":
    replay()
