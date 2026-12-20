"""Candidate-only callbacks for externally supplied numerical gradient checkers.

Input is one released blind description. The earlier, conformance-tested tape
interpreters execute that description. They provide the candidate function and
its reported gradient; the third-party tool supplies the numerical comparison.
The published oracle, case solutions, earlier decisions and repair code are
outside this interface. An interpreted blind description and a caller's native
application source are distinct input formats.
"""
from dataclasses import dataclass
from types import ModuleType

import numpy as np

from independent_evaluation import checker, runtime


class UnsupportedCase(ValueError):
    """A blind case falls outside the adapter's supported execution contracts."""


class OutOfDomain(ValueError):
    """The checker requested a value outside the source parameter domain."""


@dataclass
class Candidate:
    row: dict
    names: tuple[str, ...]
    bounds: np.ndarray
    backend: str
    _interpreter: ModuleType

    def _vector(self, x):
        coords = np.asarray(x)
        if np.iscomplexobj(coords):
            raise UnsupportedCase("complex perturbations are outside the declared real domain")
        coords = np.asarray(coords, dtype=float)
        if coords.shape != (len(self.names),) or not np.all(np.isfinite(coords)):
            raise ValueError("expected a finite real vector in original parameter order")
        if np.any(coords < self.bounds[:, 0]) or np.any(coords > self.bounds[:, 1]):
            raise OutOfDomain("requested point is outside the declared parameter domain")
        return coords

    def value(self, x):
        value = float(self._interpreter.forward(self.row, self._vector(x)))
        if not np.isfinite(value):
            raise ArithmeticError("candidate returned a nonfinite scalar")
        return value

    def gradient(self, x):
        point = self._vector(x)
        _, grad = self._interpreter.candidate(self.row, point)
        grad = np.asarray(grad, dtype=float)
        if grad.shape != point.shape or not np.all(np.isfinite(grad)):
            raise ArithmeticError("candidate did not return one finite derivative per original parameter")
        return grad


def adapt(row):
    """Return scalar/gradient callbacks, or fail explicitly for an unsupported case."""
    if set(row) != {"id", "source", "candidate", "coordinates", "execution"}:
        raise UnsupportedCase("expected the released blind input schema")
    cfg = row["candidate"]
    public_fusion = isinstance(cfg,str) and cfg.startswith("PennyLane 0.45.1. Apply RY(t,0), then qml.ctrl(")
    if not isinstance(cfg,dict) and not public_fusion:
        raise UnsupportedCase("unknown candidate description")
    names = tuple(row["coordinates"]["ordered_parameters"])
    if not names or tuple(row["coordinates"]["trainable"]) != names or tuple(row["source"]["parameters"]) != names:
        raise UnsupportedCase("unsupported parameter order or trainability")
    e = row["execution"]
    if (e.get("device"), e.get("shots"), e.get("qnode_interface"), e.get("framework")) != (
        "default.qubit", None, "autograd", "PennyLane 0.45.1"
    ):
        raise UnsupportedCase("unsupported backend, shot, interface or framework specification")
    if set(row["source"]["domains"]) != set(names):
        raise UnsupportedCase("missing parameter domains")
    bounds = np.array([row["source"]["domains"][n] for n in names], dtype=float)
    if bounds.shape != (len(names),2) or not np.isfinite(bounds).all() or np.any(bounds[:,0] >= bounds[:,1]):
        raise UnsupportedCase("expected one finite, nondegenerate interval per parameter")
    modules = [m for m in (checker,runtime) if m.supports(row)]
    if len(modules) != 1:
        raise UnsupportedCase("no unambiguous candidate interpreter for this description")
    if modules[0] is checker:
        backend = "PennyLane mapped-coordinate tape"
    elif public_fusion or "operation" in cfg or "backend" in cfg:
        backend = "PennyLane native QNode"
    else:
        backend = "NumPy explicit tape or gradient algorithm"
    return Candidate(row,names,bounds,backend,modules[0])
