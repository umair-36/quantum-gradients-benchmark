# Checking source values at the neighboring inputs used by PyTorch

This post hoc comparison asks whether testing the nearby outputs already requested by PyTorch would reveal the four discrepancies missed at the center. It uses the 166 distinct case descriptions and their interpreters. The original [external checker protocol](PROTOCOL.md) also evaluates 179 native configurations. The timings here cover only the interpreters.

Run the following command at the project root with the numerical environment active. The two optional paths below keep the distributed results intact. Omitting the options replaces the corresponding files in `third_party_evaluation/output/`.

```console
python -B -m third_party_evaluation.stencil --out rerun_stencil.json --details rerun_points.jsonl
```

The [summary](output/stencil.json) gives decisions, evaluation counts and elapsed times. The [per-input records](output/stencil_points.jsonl) contain the case ID, position in the original list of probes, coordinates, decisions, largest neighboring value discrepancy, counts and three sets of timings. The command reads the stored detector decisions and case labels only after all timings have been collected. It checks the reproduced center decisions, probe coordinates and PyTorch callback counts against the saved runs. Wall times depend on the machine and its load.

## What each check uses

All checks use the same 2,978 center inputs. The other 342 inputs would require a perturbation outside the declared domain. For each eligible center, PyTorch uses a step of `1e-6` in one caller coordinate at a time, in double precision on the CPU. Full reverse-mode checking uses PyTorch's absolute tolerance of `1e-5` and relative tolerance of `1e-3`. Candidate and source values are compared at absolute tolerance `1e-10`.

* **Combined** records the actual forward values requested by stock PyTorch. It flags a center if PyTorch flags the derivative or the source and candidate values disagree at the center.
* **Extended** also compares each recorded neighboring candidate value to the source at that same input. Both sides of every coordinate are evaluated, even when a previous comparison has failed. The check needs two additional source values per coordinate and reuses all the candidate calls. For the three special circuit families the source helper also returns a derivative, which this test discards.
* **Source checker** requests a joint value and gradient from the same candidate interpreter. It compares these with the source value and gradient at the center. For primitive gates, the reference uses one center evaluation plus four source evaluations per coordinate for fourth-order finite differences. For the three special families, the reference uses a closed form for both quantities. The allowed error for a component with source derivative r is `1e-8 + 1e-6 * abs(r)`.
* **Two-point source gradient** reuses the two source values per coordinate to estimate the derivative by a central difference. It compares that estimate to the reported derivative at the center, using the same componentwise tolerance as the source checker. This diagnostic is computed outside the timed comparisons.

A flag at a neighboring input identifies a difference in the two functions nearby. The source-gradient comparison evaluates a particular derivative at the center. These checks can produce the same decisions on a finite set without being equivalent for all step sizes and tolerances.

## Reading the results

| Check | Flags among 692 incorrect derivatives | Other flags | Affected cases flagged | Controls flagged |
|---|---:|---:|---:|---:|
| Combined | 688 | 0 | 47/47 | 0/119 |
| Extended | 692 | 0 | 47/47 | 0/119 |
| Source checker | 692 | 0 | 47/47 | 0/119 |
| Two-point source gradient | 692 | 0 | 47/47 | 0/119 |

The combined check uses 2,978 center source values. Extending it requires 13,804 more, for 16,782 total. The two checks share 19,120 candidate forward callbacks and 10,632 gradient callbacks. The source checker uses 2,978 joint candidate calls, 30,046 primitive source evaluations and 108 closed-form value-and-gradient calls. The script counts candidate callbacks directly. Source counts follow from the number of values requested by each rule. A gradient callback invokes a joint evaluator and discards the value. These counts measure software requests. They do not count low-level gates, simulator executions or hardware shots.

## Step-size illustration

Run `python -B -m third_party_evaluation.sensitivity` for a [separate example](output/sensitivity.json) outside all benchmark counts. A slope error of about `5e-5` produces a maximum neighboring value gap of about `5e-11` at step `1e-6` and `5e-10` at step `1e-5`. Only the larger step exposes the gap at value tolerance `1e-10`. PyTorch accepts both.

## Timing procedure

One process runs the checks serially with one PyTorch intra-op thread. Each case starts with an untimed execution of both methods at its first eligible center. Each center then receives three paired repetitions. The first method alternates between consecutive eligible centers and between repetitions at the same center. Each repetition therefore has 1,489 centers with each method first. The script checks the decisions and callback counts for consistency across repetitions.

For each eligible center, `perf_counter` measures the combined check through the center-value decision, then the incremental time for all neighboring comparisons. Their sum gives the extended time. A separate interval measures the source checker. The timers include calls to the interpreters and numerical decisions. They exclude loading, generating probes, checking eligibility, warming up, computing the two-point diagnostic, aggregating the final scores and writing files.

For each repetition index the script sums the measured intervals across all centers. The summary gives these three totals under `seconds_by_repetition` and the median of the three totals for each method under `seconds`. The extended median is computed from the three extended totals directly. Interpreter caches persist within the process. The comparison describes this local software stack and the relative expense of its source and candidate calls.
