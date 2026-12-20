# Replaying a proposed repair

The [constrained maintenance task](MAINTENANCE.md) preserves the candidate pipeline and allows only a constant matrix at the final gradient conversion. It covers 61 cases with explicit coordinate maps. The numerical replacement task below accepts an unrestricted callable. Run `python -B -m repair_validation.source_only` to reproduce the 799 passing results obtained by ignoring the candidate and evaluating the source. The [recorded results](output/source_only.json) contain the inputs and errors by case.

## Numerical replacement

The callable runner scores a candidate implementation on a previously adjudicated blind case. It recomputes the reference expectation and gradient from the released source, then compares them with the returned scalar and ordered gradient. For each of the 47 affected cases, it reuses the discovery witness and the 16 primary fresh assignments from the original repair study. These coordinates are now public. A new solver evaluation can use this interface as a regression test.

Use the pinned quantum environment described in the [setup instructions](../README.md#installation) and run the commands from the repository root. Only the challenge summary command requires the Python standard library alone.

~~~~console
python -B -m repair_validation.summarize
python -B -m repair_validation.example
python -B -m repair_validation.replay --case b-c0a63478edc4007c7ce75906 --solver repair_validation.example:retained_map
~~~~

Each command prints JSON and accepts `--output FILE`. Saved results for the first two commands are in `repair_validation/output/fresh_challenges.json` and `repair_validation/output/mapped_scale.json`.

## Providing a repair

Pass the name of an importable local Python function as `--solver module:function`. The callable receives `(case, x)`. The first argument contains the visible blind record, including the source and candidate descriptions. The second is a tuple of original parameter values in `case["source"]["parameters"]` order. Return a pair containing a real scalar and a one-dimensional real gradient of that same length. A one-parameter gradient still needs a length-one vector. Solver implementations can use different libraries, gates or differentiation procedures. The evaluator imports and runs the module locally.

The source value and componentwise gradient tolerances come from the case. Report labels distinguish forward mismatch, silent gradient mismatch, malformed result, nonfinite result and callback exception. A forward mismatch has priority when both value and gradient differ. The replay command returns exit code zero only if all 17 points agree. An invalid case ID or failure of the reference executor stops the command.

The callable may edit any component, change the differentiation method, or bypass the candidate and evaluate the visible source directly. All of these choices can earn the same numerical score. The original grader for the 47 reference edits accepted a fixed set of patch descriptions. Its per-case records give the executed repair and its scope. A user who requires a particular feature must specify that requirement and check the submitted implementation separately.

## Worked example

The Bell circuit in `b-c0a63478edc4007c7ce75906` binds two user coordinates through a scaling map. The original gradient drops the scale. One historical fix removes the map, and another keeps the map and restores the correct pullback. An additional deliberate negative control uses the corrected implementation at the discovery witness and the original elsewhere.

| Executed variant | Witness agrees | Fresh assignments agreeing |
| --- | --- | ---: |
| Original | No | 1/16 |
| Remove the map | Yes | 16/16 |
| Retain the map and correct the pullback | Yes | 16/16 |
| Correct the discovery witness only | Yes | 1/16 |

The example output records every point, the source and returned gradients, and the configuration executed for each released variant. It compares the coordinate map and ordered transform fields of those configurations. A separate instrumented run at the archived witness records which argument PennyLane differentiated, the resulting internal gradient, the matrix used to convert that gradient, and the gradient actually returned. It also records dispatch of the two passes in order. A pass can run without finding a gate to rewrite.

To repeat that trace, run the following Python code from the repository root in the pinned environment. The trace routine checks that the matrix acting on the internal gradient reproduces the returned gradient and that the instrumented execution agrees with a plain execution.

```python
import json
from pathlib import Path

import numpy as np
from production_corpus.map_repair import execution_trace

archive = json.loads(Path("production_corpus/output/map_repair.json").read_text(encoding="utf-8"))
case = next(p for p in archive["original_pairs"] if p["source_hash"] == archive["source_hash"])
witness = next(c for c in case["checks"] if archive["original_witness_id"] in c["archived_case_ids"])
point = witness["assignment"]
mapped = 2 * np.array([point["a"], point["b"]])
for variant, multiplier in [("original", 1), ("replacement", 2)]:
    trace = execution_trace(case["source_ir"], case[variant], point)
    np.testing.assert_allclose(trace["differentiated_coordinates"], mapped)
    np.testing.assert_allclose(trace["matrix_used_for_pullback"], multiplier * np.eye(2))
    print(variant, trace["mapped_gradient"], trace["returned_original_gradient"])
```

At this point both executions give the same internal gradient, approximately `[0.324934, 0.186035]`. Only the second returns twice that gradient in caller coordinates. The archived trace and source for the instrumenter are in this repository.

## Stratified checks

The grader chose the first discovery input where the forward values agreed and the reported gradient differed from the source gradient. If it found no such input, it used the first forward mismatch. Each repair then received eight uniformly sampled interior inputs, two perturbations of that witness and six inputs from the benchmark's mixed sampler.

The archived field `rule_probe` identifies the mixed sampler. Of its 282 accepted inputs, 20 came from explicit conditions in the candidate rule, 118 from preset gate angles, 61 from a grid and 83 from interior sampling. The faulty pipelines failed at 234 of these inputs and their repairs passed at all 282.

The summary reads `independent_evaluation/output/adjudications.jsonl`, groups primary results by blind case, and excludes the discovery witness and eight later targeted inputs. Every one of the 752 primary fresh checks passed after repair. Before repair, 612 had silent gradient mismatches, 48 had a forward mismatch and 92 agreed. The output breaks these counts down by probe type and mechanism and identifies the mechanisms with an original failure. The same cases contribute to several probe types.
