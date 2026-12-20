# Four-session repair pilot

Four new OpenAI Codex sessions each reviewed the same 166 cases in the same order. Each session submitted a Python program that selected an edit site or left the case unchanged, gave a one-sentence reason and supplied an executable correction for every proposed edit. The instructions asked the sessions to retain useful pipeline features. They could change any part of the implementation. The separate matrix-only repair task imposes different constraints.

## Inputs and interpretation

Sessions P and R received the [basic data](packets/basic.jsonl) with case specifications, candidate implementations in the common modules, source and candidate values, forward checks and PyTorch diagnostics. Q and S also received source and candidate gradients, archived examples and, where available, a contrasting pipeline at the same input in the [extended data](packets/extended.jsonl). Both sets of diagnostics already flagged every affected case. Related controls, the number of archived examples and contrasting pipelines could suggest a diagnosis or repair.

Each session started without earlier conversation history and submitted once without scoring feedback. The instructions limited access to the assigned data, common code, the session's own directory and local numerical libraries. They excluded reference edits, graders, other sessions, network access and withheld tests. The sessions shared a workspace and these restrictions relied on instruction following. The host used its default GPT-6-family model without a recorded snapshot or seed. Assignment by launch label was nonrandom. The same cases and follow-up inputs recur across sessions. The results describe these four submissions only. They do not establish an advantage from additional evidence or predict human debugging performance.

## Replay

Use a working copy and the numerical environment in the [root instructions](../README.md). From the package root, run each command in its own process. The score and summary commands replace the corresponding files under `agent_trial/output/`. They use the submitted programs without calling a model.

```console
python -B -m agent_trial.score P
python -B -m agent_trial.score R
python -B -m agent_trial.score Q
python -B -m agent_trial.score S
python -B -m agent_trial.summarize
python -B -m agent_trial.diagnosis_audit
```

To regenerate the inputs before scoring, first run `python -B -m agent_trial.prepare` and then `python -B -m agent_trial.challenges`. These commands recreate the two data files and the [scoring inputs](output/challenges.json) from the distributed benchmark. Each participant's score file records the SHA-256 digests of the submitted program and assigned data. Replaying the code reproduces the evaluation. Generating new submissions would be another experiment.

## What the grader measured

The [summary](output/summary.json) and [paired results](output/paired.json) separate accepted edit sites, numerical agreement and observed features. Each session selected an accepted site in 47/47 affected cases, passed all 47 discovery inputs and all 752 follow-ups, and left all 119 controls unchanged. For an unchanged case the grader uses the original pipeline's results. Each control has one supplied input and two additional interior inputs.

Site scoring checks broad categories against the list in [challenges.py](challenges.py). For example, coordinate conversion covers four different errors. A separate coding agent retrospectively judged the specificity of each submitted reason with the results available. Under the strict criterion P and R each gave 23 specific explanations and Q and S each gave 22. The [audit](output/diagnosis_audit.json) lists the criteria and sentences. Its script reapplies those recorded judgments.

For the first follow-up of each repair, [score.py](score.py) recorded quantum node arguments, pending transforms and operations. All sessions retained the expected internal coordinates and ordered transforms in 23/23 affected map cases. The common interpreter treats adjoint expansion as vacuous on primitive gates. A queued transform need not change a gate. None of the four submissions retained the exponential operator in the nine affected exponential cases. Only Q retained the controlled fused block, identified here by its controlled phase operation. [summarize.py](summarize.py) defines the three trace checks. These observations apply to the traced calls.
