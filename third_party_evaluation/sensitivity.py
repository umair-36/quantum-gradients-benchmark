"""Post hoc illustration outside the scored benchmark, using the same fusion bug.

Prepare RY(v)|0> on the target before the controlled block. Its overlap with
the Hadamard image is (sin v + cos v)/sqrt(2) = sin(v + pi/4). Thus the
source expectation of X on the control is sin(t) sin(v + pi/4). Replacing
H with iH on the controlled branch makes the real overlap and output zero.

At t=0, v=-pi/4+delta, the t slope differs by sin(delta), while the value
gap at either t neighbor is only |sin(h) sin(delta)|. The v neighbors agree.
We chose delta to put the first gap below the value tolerance at h=1e-6
and above it at h=1e-5. This illustrates fixed-step sensitivity only.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from .run import SETTINGS, torch_api


def block():
    qml.H(1)


class Endpoint:
    def __init__(self, body):
        @qml.qnode(qml.device("default.qubit", wires=2), interface="autograd", diff_method="backprop")
        def circuit(x):
            qml.RY(x[0], 0)
            qml.RY(x[1], 1)
            qml.ctrl(body, control=0)()
            return qml.expval(qml.X(0))

        self.circuit = circuit
        self.values = {}

    def value(self, x):
        value = float(self.circuit(pnp.array(x, requires_grad=True)))
        self.values[tuple(x)] = value
        return value

    def gradient(self, x):
        return np.asarray(qml.grad(self.circuit)(pnp.array(x, requires_grad=True)))


def diagnose():
    torch, scalar, _ = torch_api()
    delta = 5e-5
    point = np.array([0., -math.pi / 4 + delta])
    source = Endpoint(block)
    candidate = Endpoint(qml.transforms.single_qubit_fusion(block))
    ref, reported = source.gradient(point), candidate.gradient(point)
    np.testing.assert_allclose(ref, [math.sin(delta), 0.], rtol=0, atol=1e-14)
    tolerance = 1e-8 + 1e-6 * np.abs(ref)
    gradient_pass = bool(np.all(np.abs(ref - reported) <= tolerance))
    value_atol = 1e-10
    runs = []
    for h in (1e-6, 1e-5):
        candidate.values.clear()
        x = torch.tensor(point, dtype=torch.float64, requires_grad=True, device="cpu")
        settings = {**SETTINGS, "eps": h}
        passed = torch.autograd.gradcheck(lambda u: scalar.apply(u, candidate), (x,), **settings)
        # Reuse exactly the candidate forward values seen by stock gradcheck.
        gaps = {}
        for label, offset in zip(("center", "t-", "t+", "v-", "v+"),
                                 ((0, 0), (-h, 0), (h, 0), (0, -h), (0, h)), strict=True):
            y = point + offset
            gaps[label] = abs(source.value(y) - candidate.values[tuple(y)])
        value_pass = max(gaps.values()) <= value_atol
        if gradient_pass or not passed or value_pass != (h == 1e-6):
            raise AssertionError((h, reported, gaps, passed))
        runs.append(dict(settings=settings, gradcheck_pass=passed, absolute_value_gaps=gaps,
                         center_and_neighbors_pass=value_pass, combined_pass=passed and value_pass))
    return dict(scope="Post hoc illustration outside the scored benchmark",
                pennylane=qml.__version__, torch=str(torch.__version__), coordinates=["t", "v"],
                point=point.tolist(), delta=delta, value_atol=value_atol,
                source_gradient=ref.tolist(), reported_gradient=reported.tolist(),
                gradient_tolerances=tolerance.tolist(), source_gradient_pass=gradient_pass, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(diagnose(), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
