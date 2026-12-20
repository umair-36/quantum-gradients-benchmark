"""Re-evaluate all stored corpus observations on their declared inputs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from check_records import DATA, rows
from independent_evaluation import authority
from independent_evaluation.grade import numerical


def check_pair(job):
    pair, observations = job
    maxima = Counter()
    cohorts = Counter()
    for observation in observations:
        point = observation["assignment"]
        ref = authority.truth(pair, point)
        actual = authority.original(pair, point)
        for name, value in (("expected_value", ref[0]), ("expected_gradient", ref[1]),
                            ("observed_value", actual[0]), ("observed_gradient", actual[1])):
            difference = float(np.max(np.abs(np.asarray(value) - observation[name])))
            if not np.allclose(value, observation[name], rtol=1e-12, atol=1e-12):
                raise ValueError(f"{observation['evidence_id']}: {name} differs by {difference:g}")
            maxima[name] = max(maxima[name], difference)
        result = numerical(ref, actual, observation["tolerances"])
        expected = observation["label"]
        if result["label"] != ("agreement" if expected == "preserved" else expected):
            raise ValueError(f"{observation['evidence_id']}: verdict changed")
        cohorts[observation["cohort"]] += 1
    return cohorts, maxima


def replay(workers):
    cases = rows(DATA / "cases.jsonl")
    evidence = defaultdict(list)
    for observation in rows(DATA / "evidence.jsonl"):
        evidence[observation["pair_id"]].append(observation)
    if {p["pair_id"] for p in cases} != set(evidence):
        raise ValueError("Corpus pair IDs differ from evidence IDs")
    jobs = [(p, evidence[p["pair_id"]]) for p in cases]
    cohorts, maxima = Counter(), Counter()
    with ProcessPoolExecutor(workers) as pool:
        for counts, deviations in pool.map(check_pair, jobs):
            cohorts.update(counts)
            for name, delta in deviations.items():
                maxima[name] = max(maxima[name], delta)
    print(f"{len(cases)} pairs. Observations by cohort: {dict(cohorts)}.")
    print(f"Largest absolute deviations: {dict(maxima)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    replay(parser.parse_args().workers)
