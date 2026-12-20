"""Exact Fourier certificates for the ideal expectations and affine pullbacks of fresh controls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import itertools
import math

import numpy as np
import sympy as sp

from . import OUT, pipelines
from qgc.data import digest, read_rows, save
from qgc import engine


# A Pauli term is stored as c * z^p * exp(i k.x) P, z=exp(i pi/4).
# z^4=-1 gives the unique rational basis 1,z,z²,z³. There is no floating
# point or trigonometric simplifier in the expansion or its zero tests.
def accumulate(terms, pauli, frequency, phase, coeff):
    quotient, power = divmod(phase, 4)
    key = (pauli, frequency, power)
    terms[key] += (-coeff if quotient % 2 else coeff)


def replace(word, wire, char):
    return word[:wire] + char + word[wire + 1:]


@lru_cache(maxsize=16)
def cx_image(control, target):
    # Clifford conjugation of the two-wire observable, with signed integer entries.
    gate = np.array([[1,0,0,0], [0,1,0,0], [0,0,0,1], [0,0,1,0]])
    observable = gate.T @ np.kron(engine.PAULIS[control], engine.PAULIS[target]) @ gate
    for a,b in itertools.product("IXYZ", repeat=2):
        trial = np.kron(engine.PAULIS[a], engine.PAULIS[b])
        for sign in (1, -1):
            if np.array_equal(observable, sign * trial):
                return a, b, sign
    raise ArithmeticError("unrecognized CNOT Pauli image")


def fourier(source):
    params = source["parameters"]
    terms = {(source["observable"], (Fraction(0),) * len(params), 0): Fraction(1)}
    for gate in reversed(source["gates"]):
        following = defaultdict(Fraction)
        op, wires = gate["op"], gate["wires"]
        w = wires[0]
        if op.startswith("R"):
            e = gate["angle"]
            offset = 4 * Fraction(e["offset_pi"])
            if offset.denominator != 1 or Fraction(e["offset_radians"]) != 0:
                raise ValueError("This exact certificate needs angle offsets in integer multiples of pi/4")
            delta = tuple(Fraction(e["coefficients"].get(p, "0")) for p in params)
        for (word, k, phase), coeff in terms.items():
            axis = word[w]
            if op == "CX":
                v = wires[1]
                a,b,sign = cx_image(axis, word[v])
                accumulate(following, replace(replace(word,w,a),v,b), k, phase, coeff*sign)
            elif op == "H":
                image = {"I":"I","X":"Z","Z":"X","Y":"Y"}[axis]
                accumulate(following, replace(word,w,image), k, phase, -coeff if axis=="Y" else coeff)
            elif axis in ("I", op[1]):
                accumulate(following, word, k, phase, coeff)
            else:
                # U† P U = cos(theta) P + i sin(theta) QP, with Q the gate axis.
                remaining = (set("XYZ") - {op[1], axis}).pop()
                cross_sign = -1 if op[1]+axis in ("XY","YZ","ZX") else 1
                for orientation in (1, -1):
                    freq = tuple(ka + orientation*da for ka,da in zip(k,delta,strict=True))
                    shifted = phase + orientation*int(offset)
                    accumulate(following, word, freq, shifted, coeff/2)
                    accumulate(following, replace(word,w,remaining), freq, shifted-2,
                               cross_sign*orientation*coeff/2)
        terms = {k:c for k,c in following.items() if c}
    expansion = defaultdict(lambda: [Fraction(0) for _ in range(4)])
    for (word, freq, phase), coeff in terms.items():
        if all(char in "IZ" for char in word):
            expansion[freq][phase] += coeff
    spectrum = dict(sorted((freq, c) for freq,c in expansion.items() if any(c)))
    for freq,(a,b,c,d) in spectrum.items():
        opposite = tuple(-k for k in freq)
        if spectrum.get(opposite) != [a,-d,-c,-b]:
            raise ArithmeticError("Pauli expectation violates exact Fourier conjugate symmetry")
    return spectrum


def trig_form(expansion, names):
    zero = (Fraction(0),)*len(names)
    atoms = sp.symbols(names)
    parts = []
    for freq, (a,b,c,d) in expansion.items():
        if freq < zero:
            continue
        real = sp.Rational(a) + (sp.Rational(b)-sp.Rational(d))*sp.sqrt(2)/2
        imag = sp.Rational(c) + (sp.Rational(b)+sp.Rational(d))*sp.sqrt(2)/2
        if freq == zero:
            if imag != 0:
                raise ArithmeticError("an expectation cannot have an imaginary constant")
            parts.append(real)
        else:
            phase = sum(sp.Rational(k)*x for k,x in zip(freq,atoms,strict=True))
            parts.extend([2*real*sp.cos(phase), -2*imag*sp.sin(phase)])
    return str(sum(parts))


def evaluate(expansion, params, point):
    x = np.array([point[p] for p in params])
    value = 0j
    grad = np.zeros(len(x), dtype=complex)
    for freq, basis_coeff in expansion.items():
        k = np.array(freq, dtype=float)
        coeff = sum(float(c) * np.exp(1j*p*math.pi/4) for p,c in enumerate(basis_coeff))
        unit = coeff * np.exp(1j * (k @ x))
        value += unit
        grad += 1j * k * unit
    if abs(value.imag)>1e-11 or np.max(abs(grad.imag))>1e-11:
        raise ArithmeticError("a real expectation produced an imaginary Fourier component")
    return float(value.real), grad.real


def stage_gradient(stage, dim):
    # Independently differentiate the six specified stage operations.
    ys = list(sp.symbols(f"x0:{dim}"))
    xs = ys.copy()
    if stage == "double_first":
        ys[0] = 2*xs[0] + sp.pi/4
    elif stage == "half_last":
        ys[-1] = xs[-1]/2
    elif stage == "negate_first":
        ys[0] = -xs[0]
    elif stage == "swap_ends":
        ys[0], ys[-1] = xs[-1], xs[0]
    elif stage == "shear_first":
        ys[0] = xs[0]+xs[-1]
    elif stage == "shear_last":
        ys[-1] = xs[-1]-xs[0]
    else:
        raise ValueError("unknown coordinate stage")
    return sp.Matrix(ys).jacobian(xs)


def multiplier(config, dim):
    a,b = [stage_gradient(s,dim) for s in config["stages"]]
    total = b*a
    returned = {"chain": total.T, "signed_unit": total.applyfunc(sp.sign).T,
                "stage_order": b.T*a.T}[config["rule"]]
    # Final-coordinate gradients equal T^-T times original gradients.
    return returned * total.T.inv()


def serialized(matrix):
    return [[str(c) for c in r] for r in matrix.tolist()]


def public_modes(expansion):
    return [{"frequency":list(map(str,k)), "coefficient_in_z_basis":list(map(str,c))}
            for k,c in expansion.items()]


def linear_combination(weighted):
    result = defaultdict(lambda: [Fraction(0) for _ in range(4)])
    for factor, terms in weighted:
        for k,c in terms.items():
            for j,val in enumerate(c):
                result[k][j] += factor * val
    return {k:c for k,c in sorted(result.items()) if any(c)}


def occurrence_contrasts(source, exact, inactive):
    """Untie one rotation at a time; account for every occurrence of a canceled input."""
    names = source["parameters"]
    angles = {}
    for j,g in enumerate(source["gates"]):
        if not any(Fraction(g.get("angle", {}).get("coefficients", {}).get(p, 0)) for p in inactive):
            continue
        shifted = []
        for offset in (Fraction(1,2), Fraction(-1,2)):
            copy = deepcopy(source)
            angle = copy["gates"][j]["angle"]
            angle["offset_pi"] = str(Fraction(angle["offset_pi"]) + offset)
            shifted.append(fourier(copy))
        plus, minus = shifted
        first = linear_combination([(Fraction(1,2),plus), (Fraction(-1,2),minus)])
        second = linear_combination([(Fraction(1,2),plus), (Fraction(1,2),minus), (-1,exact)])
        angles[j] = (first, second)
    result = []
    for p in inactive:
        slope_sum, occurrences = [], []
        for j,(first,second) in angles.items():
            coeff = Fraction(source["gates"][j]["angle"]["coefficients"].get(p, 0))
            if not coeff:
                continue
            slope_sum.append((coeff,first))
            contributions = []
            for point in [dict.fromkeys(names,0.), {n:(i+1)*math.pi/8 for i,n in enumerate(names)}]:
                slope = evaluate(first,names,point)[0]
                curvature = evaluate(second,names,point)[0]
                h = .001
                contributions.append({"assignment":point, "gate_angle_partial":slope,
                    "tied_original_coordinate_contribution":float(coeff)*slope,
                    "independently_perturb_this_gate_by":h,
                    "value_change":slope*math.sin(h)+curvature*(1-math.cos(h))})
            occurrences.append({"gate_index_zero_based":j, "op":source["gates"][j]["op"],
                "coordinate_coefficient":str(coeff),
                "gate_angle_partial_identically_zero_on_tied_domain":not first,
                "gate_angle_curvature_identically_zero_on_tied_domain":not second,
                "probes":contributions})
        if linear_combination(slope_sum):
            raise ArithmeticError("individual gate contributions fail to cancel on the tied program")
        if any(not g["gate_angle_partial_identically_zero_on_tied_domain"] for g in occurrences):
            kind = "nonzero_occurrence_derivatives_cancel_in_original_coordinate"
        elif any(not g["gate_angle_curvature_identically_zero_on_tied_domain"] for g in occurrences):
            kind = "stationary_on_tied_domain_but_an_independent_rotation_changes_the_value"
        else:
            kind = "each_single_rotation_perturbation_is_invisible_on_the_tied_domain"
        result.append({"coordinate":p,"classification":kind,
            "occurrence_derivatives_sum_to_zero_on_entire_domain":True, "occurrences":occurrences})
    return result


def native_contrasts(sources, spectra):
    """Join independently proposed native programs and coordinate slices at identical readouts."""
    from .anchors import EXPRESSIONS
    native = {(s["family"],s["program"]["structure"],s["program"]["observable"]):s
              for s in sources.values() if s["program"]["mode"] == "native"}
    comparisons = []
    for target in sources.values():
        program = target["program"]
        base = native.get((target["family"],program["structure"],program["observable"]))
        if not base or program["mode"] != "affine_slice":
            continue
        names = target["coordinate_order"]
        matrix = [[Fraction(EXPRESSIONS[b].get(p,0)) for p in names] for b in program["binding"]]
        offsets = [{"pi/2":Fraction(1,2),"-pi/2":Fraction(-1,2)}.get(b,0) for b in program["binding"]]
        restricted = defaultdict(Fraction)
        for k, coeff in spectra[base["source_hash"]].items():
            if len(k) != len(matrix):
                raise ArithmeticError("native binding dimension mismatch")
            frequency = tuple(sum(k[i]*row[j] for i,row in enumerate(matrix)) for j in range(len(names)))
            displacement = 4*sum(omega*b for omega,b in zip(k,offsets,strict=True))
            if displacement.denominator != 1:
                raise ValueError("native affine slice requires an unsupported constant phase")
            for power,value in enumerate(coeff):
                accumulate(restricted, "", frequency, power+int(displacement), value)
        result = defaultdict(lambda:[Fraction(0)]*4)
        for (_,k,p),c in restricted.items():
            if c:
                result[k][p] = c
        if dict(result) != spectra[target["source_hash"]]:
            raise ArithmeticError("program-specific restriction does not recover the observed readout")
        comparisons.append({
            "family":target["family"], "native_source_hash":base["source_hash"],
            "adapted_source_hash":target["source_hash"], "native_parameters":base["coordinate_order"],
            "substitution":dict(zip(base["coordinate_order"],program["binding"],strict=True)),
            "native_formula":base["real_trigonometric_formula"], "adapted_formula":target["real_trigonometric_formula"],
            "scope":"The adopted affine substitution gives exactly the same Fourier coefficients as independent gate-by-gate expansion of the adapted source. The declared native contract applies where the substituted coordinates are in its domain.",
        })
    return comparisons


def audit(pairs, evidence):
    groups = defaultdict(list)
    for e in evidence:
        groups[e["pair_id"]].append(e)
    if set(groups) != {p["pair_id"] for p in pairs}:
        raise ValueError("incomplete source, pipeline or evidence set")
    sources, expansions, records = {}, {}, []
    for p in pairs:
        src, sh, cfg = p["source_contract"], p["source_hash"], p["candidate_config"]
        names = src["parameters"]
        if digest(src) != sh:
            raise ValueError("source identity did not reproduce")
        if sh not in expansions:
            terms = expansions[sh] = fourier(src)
            active = [k for k in terms if any(k)]
            sources[sh] = {
                "source_hash": sh, "family":p["source_family"], "program":p["provenance"]["program"],
                "coordinate_order": names, "constant_expectation":not active,
                "identically_inactive_coordinates":[n for i,n in enumerate(names) if not any(k[i] for k in active)],
                "real_trigonometric_formula":trig_form(terms,names), "exact_fourier_modes":public_modes(terms),
            }
            sources[sh]["independent_occurrence_comparisons"] = occurrence_contrasts(
                src, terms, sources[sh]["identically_inactive_coordinates"])
        terms = expansions[sh]
        diff = multiplier(cfg,len(names)) - sp.eye(len(names))
        affected = [k for k in terms if any(diff*sp.Matrix(k))]
        if not terms or sources[sh]["constant_expectation"]:
            kind = "constant_readout"
        elif diff == sp.zeros(len(names)):
            kind = "varying_readout_exact_pullback_for_all_cotangents"
        elif not affected:
            kind = "varying_readout_masks_nonidentity_pullback"
        else:
            kind = "varying_readout_sensitive_to_nonidentity_pullback"
        no_error = not affected
        num_multiplier = np.array(diff + sp.eye(len(names)),dtype=float)

        def errors(point, value, grad, candidate_value, candidate_grad):
            exact_value, exact_grad = evaluate(terms,names,point)
            return {
                "source_value": abs(exact_value-value),
                "source_gradient":float(np.max(abs(exact_grad-grad))),
                "candidate_value":abs(exact_value-candidate_value),
                "candidate_gradient_under_mapped_tape_assumption":float(np.max(abs(num_multiplier@exact_grad-candidate_grad))),
            }

        residuals = []
        for e in groups[p["pair_id"]]:
            residuals.append(errors(e["assignment"], e["expected_value"], e["expected_gradient"],
                                    e["observed_value"], e["observed_gradient"]))
        # Source-domain eighth turns and the earlier local sampler's near-zero scale.
        zero = dict.fromkeys(names, 0.)
        ordinary = {n: (i+1)*math.pi/8 for i,n in enumerate(names)}
        probes = []
        for label, point in [("origin", zero), ("interior",ordinary)] + [
                (f"origin_neighbor_{n}", {**zero,n:0.001}) for n in names]:
            value, grad = evaluate(terms,names,point)
            v2,g2 = engine.high_precision_reference(src,point)
            cv,cg = pipelines.execute(src,cfg,point)
            residuals.append(errors(point,v2,g2,cv,cg))
            probes.append({"role":label,"assignment":point, "exact_formula_value":value,
                           "exact_formula_gradient":grad.tolist(),"candidate_value":cv,"candidate_gradient":cg})
        maximum = {key:max(r[key] for r in residuals) for key in residuals[0]}
        if maximum["source_value"] > 1e-11 or maximum["source_gradient"] > 1e-11:
            raise ArithmeticError(f"Source Fourier reference disagrees for {sh}: {maximum}")
        agrees = maximum["candidate_value"] < 1e-10 and maximum["candidate_gradient_under_mapped_tape_assumption"] < 1e-8
        records.append({
            "pair_id":p["pair_id"], "source_hash":sh, "family":p["source_family"],
            "direct_models": sorted({x["model"] for x in p["proposals"] if x["direct"]}),
            "classification":kind, "pullback_identity_on_all_cotangents":diff==sp.zeros(len(names)),
            "pullback_identity_on_this_source_gradient_on_entire_domain":no_error,
            "error_matrix_in_original_coordinates":serialized(diff),
            "affected_nonzero_source_frequencies":[list(map(str,k)) for k in affected],
            "candidate_matches_certificate_at_checked_points":agrees, "max_abs_error":maximum,
            "archived_points_rechecked":len(groups[p["pair_id"]]), "independent_probes":probes,
        })
    return {
        "scope":"Each source expectation is an exact finite Fourier polynomial on its declared real coordinate domain. The affine result is exact for each program assuming the transformed tape computes the lowered expectation and last-coordinate gradient. The realized software is checked at archived and independent points.",
        "construction":"Conjugate the measured Pauli word backwards through each gate. Expand anticommuting rotations as cosine and sine Fourier modes with exact rational coefficients in Q[exp(i*pi/4)]. Keep only I/Z words in the zero input state. A wrong returned multiplier H is invisible for this source iff (H-I)k=0 for every frequency k with nonzero coefficient.",
        "independent_occurrence_scope":"For an identically inactive input, perturb each dependent rotation angle independently by +/-pi/2. Exact Fourier differences give that occurrence's gradient and curvature along the original parameter domain. Their coefficient-weighted first derivatives sum exactly to zero. Single-gate perturbations here are local diagnostic counterfactuals.",
        "archived_points_rechecked":sum(len(g) for g in groups.values()),
        "auxiliary_probe_count":sum(len(r["independent_probes"]) for r in records),
        "source_count":len(sources), "constant_source_count":sum(s["constant_expectation"] for s in sources.values()),
        "pair_count":len(records), "classifications":dict(Counter(r["classification"] for r in records)),
        "all_candidates_match_conditional_certificate_at_checked_points":all(r["candidate_matches_certificate_at_checked_points"] for r in records),
        "native_and_adapted_program_contrasts":native_contrasts(sources,expansions),
        "sources":list(sources.values()), "pairs":records,
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    pairs=read_rows(OUT/"fresh_pairs.jsonl")
    if not pairs:
        raise ValueError("No scored pairs available")
    result=audit(pairs,read_rows(OUT/"fresh_evidence.jsonl"))
    save(OUT/"control_audit.json",result)
    print({k:v for k,v in result.items() if k not in ("sources","pairs","construction","scope",
          "independent_occurrence_scope","native_and_adapted_program_contrasts")})
