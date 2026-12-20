# Correcting a gradient conversion while keeping the pipeline fixed

This task accepts one constant matrix per case, or a decision to leave the case unchanged. The evaluator runs the original parameter map, gate transformations and differentiation method. For internal gradient \(u\) and submitted matrix \(M\), the reported gradient is \(Mu\). The same matrix applies at every input. The evaluator also compares the computed value with the source value.

## Run the comparison

Use the numerical environment in the [setup instructions](../README.md). Run these commands from the directory containing the benchmark packages.

~~~console
python -B -m repair_validation.maintenance
python -B -m repair_validation.maintenance --output results.json
~~~

The first command prints the summary. The second also saves the individual observations. [Archived results](output/maintenance.json) include the selected pair, original multiplier, test inputs, submitted matrices and pass decisions for each case. Each list of outcomes follows the order of the corresponding list of points. For an affected case the first point is the discovery witness. The field `witness_slot` gives its position among the 20 discovery probes, starting at 1.

## Submit a matrix

~~~console
python -B -m repair_validation.maintenance --template edits.json
python -B -m repair_validation.maintenance --submission edits.json --output scored.json
~~~

Edit the generated template before running the second command. The template contains one entry for every eligible ID. Use the [visible cases](../production_corpus/output/blind/cases.jsonl) to look up each candidate and its parameter order. Each entry accepts the string "unchanged" or an object with a single field named "matrix". For instance, the following is the value of an entry that doubles both components of a two-dimensional gradient.

~~~json
{"matrix": [[2, 0], [0, 2]]}
~~~

For \(d\) original parameters, supply a \(d\times d\) array of finite real numbers. Rows index the original parameters and columns index the internal coordinates. Use the matrix that acts **from the left** on a column gradient. For two-stage cases the original matrix is `returned_gradient_left_multiplier`. For historical cases it is the transpose of `gradient.matrix`. The evaluator rejects duplicate keys, extra or missing cases, additional fields, invalid dimensions and nonnumeric or nonfinite entries. No submission code runs. A solver cannot replace the circuit by the source, remove a map or choose an edit based on the current test input through this interface.

## Which cases and inputs count?

The visible candidate must have a non-null `coordinates` field or a `coordinate_stages_in_application_order` field. This selects eight historical and 53 two-stage descriptions. The evaluator uses the first linked native configuration for each distinct description in [the crosswalk](../production_corpus/output/solutions/answers.jsonl). It regenerates the 20 discovery probes in their original order and identifies the first failure. Each of the 23 affected cases has the same witness as the [archived adjudication](../independent_evaluation/output/adjudications.jsonl). The four affected groups are loss of scale (17 cases), loss of sign (one), changed component order (one) and reversed order of two stages (four).

An affected case passes if the value and ordered gradient agree with the source at its witness and all 16 archived follow-up assignments. The 38 controls use all 20 discovery probes. Every input uses the published per-case tolerances. A change to a control counts separately even if every numerical result passes. There is no requirement to match a reference matrix entry by entry.

For a two-stage case the evaluator runs the lowered circuit in the final coordinates. For a historical case it temporarily substitutes the identity at the last gradient conversion in a single-threaded process. This exposes the internal gradient while leaving earlier computation intact. At every tested point, the evaluator checks that the value and original multiplier applied to this gradient reproduce the native pipeline's outputs to an absolute tolerance of \(10^{-12}\). Keeping the sequence of passes fixed does not establish that each pass modifies a gate on every input.

## How the four comparisons work

For a source gradient \(r\), original multiplier \(M\) and nonzero internal gradient \(u\) at the first failing probe, the one-witness correction uses

\[
M' = M + \frac{(r-Mu)u^\top}{u^\top u}.
\]

This is the smallest change in Frobenius norm that maps this particular \(u\) to \(r\). It leaves the action of the matrix on directions orthogonal to \(u\) unchanged. The chain-rule correction uses \(C^\top\), where \(C\) is the Jacobian of the full forward map. The conditional strategies leave a case unchanged when no probe fails.

| Strategy | Witnesses passed | Follow-ups passed | Cases passing all 17 tests | Controls changed |
|---|---:|---:|---:|---:|
| Leave unchanged | 0/23 | 15/368 | 0/23 | 0/38 |
| Fit one witness | 23/23 | 151/368 | 9/23 | 0/38 |
| Always apply the chain rule | 23/23 | 368/368 | 23/23 | 1/38 |
| Apply the chain rule after a failure | 23/23 | 368/368 | 23/23 | 0/38 |

All four strategies passed the numerical tests on all controls. In the one changed control, the original and chain-rule matrices act identically on all gradients of that source under the assumptions of the [Fourier audit](../production_corpus/output/control_audit.json).

This post hoc comparison uses public regression inputs and known candidate structure. Its results describe the behavior of these restricted edits. An evaluation of repair discovery would require separate arrangements for solver access and previously undisclosed follow-up inputs.
