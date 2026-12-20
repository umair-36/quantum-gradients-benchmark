# Quantum Gradients Benchmark

A quantum circuit can give an optimizer the wrong gradient even when its output is correct. In one of the two-qubit examples here, fusing gates leaves the output unchanged at a rotation angle of zero. The slope drops from about 0.7071 to zero, yet the compiled circuit passes a numerical gradient check.

Use this benchmark to reproduce gradient errors and test whether repairs hold as circuit parameters change. Each of the 166 cases pairs an original circuit with a pipeline that transforms and differentiates it. The original circuit supplies the reference value and gradient.

- **[Check the recorded results](#check-the-recorded-results)** with Python alone.
- **[Reproduce the example](#reproduce-the-example)** after [installing the numerical libraries](#installation).
- **[Test a repair](#test-a-repair)** or [evaluate your own implementation](#evaluate-your-own-implementation).

Run all commands from the repository root.

## Check the recorded results

Start with a fresh copy of the repository and Python 3.12. This step uses only the standard library.

```console
python -B check_records.py
```

The script verifies the files against the [checksum manifest](SHA256SUMS.json) and recomputes the counts from the saved records. To run the circuits yourself, continue to [Installation](#installation).

### What the counts mean

The 113 source programs form 179 circuit–pipeline pairs. Some pairs have identical descriptions once the answers and identifying details are withheld. Counting each distinct description once gives 166 cases, including 47 with a recorded failure and 119 controls.

| Check | Affected cases detected | Controls flagged |
| --- | ---: | ---: |
| Numerical gradient check on the transformed circuit | 44 of 47 | 0 of 119 |
| Same check plus a comparison of the two circuit outputs at the requested input | 47 of 47 | 0 of 119 |
| Direct comparison of values and gradients with the original circuit | 47 of 47 | 0 of 119 |

A single failing input flags a case. The second check missed four incorrect gradients in two cases, but caught both cases at other inputs. The comparison covered 2,978 inputs and excluded 342 where a perturbation would fall outside the allowed range.

## Installation

We used Python 3.12.10 on 64-bit Windows. Choose the commands for your shell and keep the environment in the directory shown. The prediction process restricts file access and looks for its libraries there.

**PowerShell**

```powershell
python -m venv quantum_gradient_corpus/.venv
.\quantum_gradient_corpus\.venv\Scripts\Activate.ps1
```

**macOS or Linux terminal**

```sh
python -m venv quantum_gradient_corpus/.venv
. quantum_gradient_corpus/.venv/bin/activate
```

With the environment active, install the dependencies and the CPU build of PyTorch.

```console
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
```

<details>
<summary>Offline installation and exact package versions</summary>

If you have all the required wheels, place them in `wheels/` and replace both installation commands with this one.

```console
python -m pip install --no-index --find-links ./wheels -r requirements.txt torch==2.14.1+cpu
```

The [package versions](quantum_gradient_corpus/requirements.lock), [Windows wheel hashes](quantum_gradient_corpus/environment/windows-wheels.lock) and [gradient checker version](third_party_evaluation/output/prediction_receipt.json) document the original environment. Package availability and floating-point results can vary across platforms.

</details>

Once installed, the examples run offline without a model account or API key.

## Reproduce the example

```console
python -B replay_witnesses.py
```

The script runs two circuits at rotation angles of zero and π. The first line shows the gate fusion example.

```text
pennylane#10172       t=0   source=+0.70710678  returned=+0.00000000  gradcheck=pass
```

Here, `source` is the slope of the original circuit and `returned` is the slope the pipeline gives the optimizer. All four lines say `gradcheck=pass` because the numerical check estimates the slope of the transformed circuit. It can agree with the reported gradient even when that gradient differs from the original.

### Compare the outputs at nearby inputs

Comparing the two circuits at the inputs sampled during numerical differentiation exposes all four discrepancies. Across the benchmark, this [extended comparison](third_party_evaluation/STENCIL.md) detected all 692 inputs with an incorrect gradient, up from 688.

```console
python -B -m third_party_evaluation.stencil --out rerun_stencil.json --details rerun_points.jsonl
python -B -m third_party_evaluation.sensitivity
```

Keep both output options to save the timing summary and individual results separately from the archived files. The second command illustrates how the step size affects detection in a separate example.

## Test a repair

Start with a two-parameter circuit. The following command compares the faulty pipeline and three proposed repairs at the original failure and 16 additional inputs.

```console
python -B -m repair_validation.example
```

Two repairs pass all 17 tests. One removes the conversion between the original and internal parameters. The other keeps it and corrects the gradient. See the [worked example](repair_validation/README.md) for the execution trace.

There are two ways to evaluate a repair. Choose the constrained task if your goal is to preserve the rest of the pipeline.

| Task | What can change | What the experiment showed |
| --- | --- | --- |
| [Numerical replacement](repair_validation/README.md) | A replacement can change any part of the pipeline. | Evaluating the original circuit directly passed all 799 tests while bypassing the pipeline. |
| [Constrained repair](repair_validation/MAINTENANCE.md) | A repair can change only the matrix that converts the internal gradient back to the original coordinates. | Of 61 eligible cases, 23 had a fault. Repairs derived from the chain rule passed every test in all 23 cases. Repairs fitted to one failing input did so in only 9. |

Run the replacement and constrained repair experiments separately.

```console
python -B -m repair_validation.source_only
python -B -m repair_validation.maintenance
```

Each reference repair passed at the original failing input and 16 more inputs. Across 47 cases, that gives 799 tests. The faulty pipelines also passed 92 of the 752 follow-ups. The other 660 exposed a difference between the faulty and repaired versions. For a breakdown by fault and sampling method, run `python -B -m repair_validation.summarize` with standard Python.

## Evaluate your own implementation

**To test a repair**, supply a Python function that returns a scalar value and a gradient in the original parameter order. Try the supplied example first, then replace the argument to `--solver` with your own `module:function`.

```console
python -B -m repair_validation.replay --case b-c0a63478edc4007c7ce75906 --solver repair_validation.example:retained_map
```

The runner executes the supplied function locally. The published test inputs are useful for regression testing. To measure performance on unseen inputs, reserve additional inputs until after collecting the proposed repairs.

**To evaluate a detector with the answers withheld**, give participants only the [case descriptions](production_corpus/output/blind/cases.jsonl), [tasks](production_corpus/output/blind/tasks.json) and [partitions](production_corpus/output/blind/partitions.json). Collect predictions before sharing the [answer mapping](production_corpus/output/solutions/answers.jsonl), [original pairs](production_corpus/output/cases.jsonl) and [numerical evidence](production_corpus/output/evidence.jsonl). The [schemas](production_corpus/output/schemas/) describe each field.

## Reproduce other results

| To check | Run |
| --- | --- |
| The 44 historical scaling tests and the traces of the faulty and repaired pipelines | `python -B -m production_corpus.map_repair` |
| 29 example circuits and 30 new programs against their upstream implementations | `python -B -m production_corpus.anchors` |
| Values, gradients and labels for 5,548 original observations and 15 additional checks | `python -B replay_observations.py --workers 3` |

The [four-session repair pilot](agent_trial/README.md) includes the inputs, submitted programs, scoring procedure and limitations. Use a separate working copy to repeat the scoring because it replaces the saved results.

### Regenerate predictions and scores

**Use a second working copy.** These commands overwrite saved predictions and results. Keep the original copy for verification and comparison. Set up the [numerical environment](#installation) in the second copy before you begin.

<details>
<summary>Commands and results to compare</summary>

Run these commands in order.

```console
python -B -m independent_evaluation.blind_run --workers 3
python -B -m independent_evaluation.grade --workers 3
python -B -m independent_evaluation.baselines
python -B -m independent_evaluation.verify
python -B -m third_party_evaluation.released
python -B -m third_party_evaluation.run --workers 3
python -B -m third_party_evaluation.score
python -B -m third_party_evaluation.diagnostics
python -B -m production_corpus.control_audit
```

The [source checker](independent_evaluation/PROTOCOL.md) uses the visible case descriptions. The [numerical gradient check](third_party_evaluation/PROTOCOL.md) uses the same input selection procedure. The `released` command reconstructs the executable settings in `third_party_evaluation/private/execution.jsonl` from the public records.

Compare the [source checker results](independent_evaluation/output/results.json), [numerical gradient results](third_party_evaluation/output/summary.json) and [individual inputs](third_party_evaluation/output/point_comparison.json) using the tolerances in each case. The [Fourier analysis](production_corpus/output/control_audit.json) assumes the transformed circuit and its internal gradient are correct. Of 66 pairs, 46 have the correct conversion and 19 exhibit a gradient error. In one case the conversion is wrong but leaves every gradient of that particular circuit unchanged.

</details>

## How the benchmark was built

The benchmark starts from fixed circuit specifications. Model-assisted proposals and hand-constructed controls were checked numerically. The reference repair rules were developed with knowledge of earlier faults and successful repairs. The probe generator was developed separately using the visible case descriptions and task instructions. The [evaluation protocol](independent_evaluation/PROTOCOL.md) describes the information available at each stage. All replays use local code and recorded inputs.

### Original circuits and licenses

The original source files, licenses and notices are preserved with the [benchmark circuits](benchmark_panel/sources/), [additional circuits](fresh_benchmark/sources/), [upstream examples](fresh_benchmark/upstream/), [source templates](production_corpus/upstream/) and [historical circuits](quantum_gradient_corpus/sources/). Each file retains its original terms.

Some paths and hashes in the records refer to earlier experiments. The public release omits internal generation logs. Use the [checksum manifest](SHA256SUMS.json) to verify the distributed files.
