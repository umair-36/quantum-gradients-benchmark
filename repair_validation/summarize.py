"""Summarize paired original and patched outcomes on the archived primary fresh checks."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .records import ADJUDICATIONS, emit, rows


def summarize(points):
    failures = [p for p in points if p["original_label"] != "agreement"]
    return {
        "points": len(points),
        "cases": len({p["case"] for p in points}),
        "mechanisms": len({p["mechanism"] for p in points}),
        "original_labels": dict(Counter(p["original_label"] for p in points)),
        "patched_labels": dict(Counter(p["label"] for p in points)),
        "original_failing_points": len(failures),
        "cases_with_original_failure": len({p["case"] for p in failures}),
        "mechanisms_with_original_failure": sorted({p["mechanism"] for p in failures}),
    }


def build():
    points = []
    archived = {}
    for row in rows(ADJUDICATIONS):
        if not row["repair"]:
            continue
        bid = row["blind_id"]
        records = row["repair"]["checks"]
        if bid in archived:
            if archived[bid] != records:
                raise ValueError("Conflicting adjudications for one blind ID")
            continue
        archived[bid] = records
        if Counter(item["kind"] for item in records) != {
            "predicted_witness": 1, "interior": 8, "near_witness": 2, "rule_probe": 6
        }:
            raise ValueError(f"Unexpected primary challenge for {bid}")
        for item in records:
            if item["kind"] != "predicted_witness":
                points.append({"case": bid, "mechanism": row["mechanism"], **item})
    by_kind = defaultdict(list)
    by_mechanism = defaultdict(list)
    for point in points:
        by_kind[point["kind"]].append(point)
        by_mechanism[point["mechanism"]].append(point)
    return {"scope": "Primary fresh checks, one record per blind case; excludes each discovery witness and the eight later targeted inputs.",
            "overall": summarize(points),
            "by_kind": {k: summarize(v) for k, v in by_kind.items()},
            "by_mechanism": {k: summarize(v) for k, v in by_mechanism.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    emit(build(), parser.parse_args().output)
