"""Compare executed edits to the archived Bell circuit with a two-coordinate scaling map."""

import argparse
from functools import lru_cache
from pathlib import Path

from .records import RELEASE, emit, row_by_id
from .replay import authority, challenge, evaluate


CASE_ID = "b-c0a63478edc4007c7ce75906"
PAIR_IDS = {
    "original": "p-ad506591834380424c5cc458",
    "removed_map": "p-a6b974ee986da1e6e1c4ce00",
    "retained_map": "p-996ca7154f308d896b4cb3c1",
}


@lru_cache(maxsize=3)
def pair(variant):
    return row_by_id(RELEASE / "cases.jsonl", "pair_id", PAIR_IDS[variant])


def execute(case, x, variant):
    candidate = pair(variant)
    if case["id"] != CASE_ID or candidate["source_contract"] != case["source"]:
        raise ValueError("The worked example only supports its specified source")
    return authority.original(candidate, x)


def original(case, x):
    return execute(case, x, "original")


def removed_map(case, x):
    return execute(case, x, "removed_map")


def retained_map(case, x):
    return execute(case, x, "retained_map")


def demonstration():
    case, original_pair, points = challenge(CASE_ID)
    witness = points[0][1]
    def witness_only(visible_case, x):
        # A deliberately witness-specific edit, supplied as a regression-test counterexample.
        return retained_map(visible_case, x) if x == witness else original(visible_case, x)

    configs = {name: pair(name)["candidate_config"] for name in PAIR_IDS}
    base = original_pair["candidate_config"]
    methods = {"original": original, "removed_map": removed_map,
               "retained_map": retained_map, "witness_only": witness_only}
    runs = {name: evaluate(case["id"], fn) for name, fn in methods.items()}
    return {
        "case": CASE_ID, "source_parameters": case["source"]["parameters"],
        "source_pair_ids": PAIR_IDS,
        "config_comparison": {
            name: {
                "parameter_map_preserved": cfg["parameter_map"] == base["parameter_map"],
                "transform_order_preserved": cfg["transforms"] == base["transforms"],
                "executed_configuration": cfg,
            } for name, cfg in configs.items()
        },
        "witness_only_definition": "Run the retained-map correction at exactly the recorded witness and the original everywhere else.",
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    emit(demonstration(), parser.parse_args().output)
