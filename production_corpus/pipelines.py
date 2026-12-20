"""Coordinate-lowering compiler and candidate differentiation, using exact rational maps."""
from copy import deepcopy
from functools import lru_cache
import math

import numpy as np
import sympy as sp

from qgc import engine
from qgc.data import packed, parse_response

STAGES = {
    "double_first": "u[first] = 2*x[first] + pi/4",
    "half_last": "u[last] = x[last]/2",
    "negate_first": "u[first] = -x[first]",
    "swap_ends": "exchange the first and last coordinates",
    "shear_first": "u[first] = x[first] + x[last]",
    "shear_last": "u[last] = x[last] - x[first]",
}
MULTI = {"swap_ends", "shear_first", "shear_last"}
RULES = {"development": ("chain", "signed_unit"), "held_out": ("chain", "stage_order")}


def stage(name, n):
    if name not in STAGES or n == 1 and name in MULTI:
        raise ValueError("coordinate stage incompatible with the source arity")
    a, b = sp.eye(n), sp.zeros(n, 1)
    if name == "double_first":
        a[0, 0], b[0] = 2, sp.Rational(1, 4)
    elif name == "half_last":
        a[-1, -1] = sp.Rational(1, 2)
    elif name == "negate_first":
        a[0, 0] = -1
    elif name == "swap_ends":
        a.row_swap(0, n-1)
    elif name == "shear_first":
        a[0, -1] = 1
    elif name == "shear_last":
        a[-1, 0] = -1
    return a, b


def validate(source, config, split):
    if not isinstance(config, dict) or set(config) != {"stages", "transforms", "rule"}:
        raise ValueError("invalid pipeline fields")
    stages = config["stages"]
    if not isinstance(stages, list) or len(stages) != 2:
        raise ValueError("exactly two successive coordinate stages required")
    for name in stages:
        stage(name, len(source["parameters"]))
    if config["rule"] not in RULES[split]:
        raise ValueError("rule outside assigned group")
    if not isinstance(config["transforms"], list) or not config["transforms"]:
        raise ValueError("a tape transform is required")
    engine.validate_candidate(engine.candidate_config(config["transforms"]), source)
    return config


@lru_cache(maxsize=256)
def compile_case(source_json, config_json):
    src, cfg = parse_response(source_json), parse_response(config_json)
    names = src["parameters"]
    (a, u), (b, v) = [stage(name, len(names)) for name in cfg["stages"]]
    total, bias = b*a, b*u+v
    inv = total.inv()
    lowered = deepcopy(src)
    for g in lowered["gates"]:
        if "angle" not in g:
            continue
        e = g["angle"]
        old = sp.Matrix([[sp.Rational(e["coefficients"].get(name, "0")) for name in names]])
        new = old*inv
        e["coefficients"] = {p: str(c) for p, c in zip(names, new, strict=True) if c}
        e["offset_pi"] = str(sp.Rational(e["offset_pi"]) - (new*bias)[0])
        if new*total != old:
            raise ArithmeticError("coordinate substitution altered the source angle")
    # Explicit lowering uses y = B(Ax+u)+v, then evaluates each gate at x(y).
    # Rows/columns remain in the original parameter order throughout.
    pullback = {"chain":total.T, "stage_order":b.T*a.T,
                "signed_unit":total.applyfunc(sp.sign).T}[cfg["rule"]]
    return (lowered, np.array(total,dtype=float), np.array(bias,dtype=float).ravel()*math.pi,
            np.array(pullback,dtype=float))


def execute(src, cfg, point):
    engine.validate_assignment(point, src)
    lowered, total, bias, pullback = compile_case(packed(src), packed(cfg))
    names = src["parameters"]
    y = total @ [point[p] for p in names] + bias
    # These intermediate coordinates have derived domains. The original-domain
    # check above is the input contract. No clipping occurs in the intermediate frame.
    value, grad = engine.candidate_result(lowered, engine.candidate_config(cfg["transforms"]),
                                          dict(zip(names, y, strict=True)))
    return value, (pullback @ grad).tolist()


def neutral(src, cfg):
    lowered, _, _, pullback = compile_case(packed(src), packed(cfg))
    matrices = []
    for name in cfg["stages"]:
        a, b = stage(name, len(src["parameters"]))
        matrices.append({"matrix":[[str(c) for c in row] for row in a.tolist()],
                         "offset_pi":[str(c) for c in b]})
    return {"coordinate_stages_in_application_order":matrices, "tape_in_final_coordinates":lowered["gates"],
            "tape_transforms_in_order":cfg["transforms"], "forward":"evaluate at the composed affine image",
            "differentiation":"PennyLane autograd backpropagation in final coordinates",
            "returned_gradient_left_multiplier":pullback.tolist()}


def equivalent_pullback(src, cfg):
    _, total, _, pullback = compile_case(packed(src), packed(cfg))
    # Entries are dyadic rationals and exactly representable at this bounded depth.
    return np.array_equal(pullback, total.T)
