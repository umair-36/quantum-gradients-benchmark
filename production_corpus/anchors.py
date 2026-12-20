"""Bounded benchmark program constructors and upstream fidelity checks."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "quantum_gradient_corpus" / "src"))
SYMBOLS = ("x", "y", "z", "w")
EXPRESSIONS = {"0": {}, "pi/2": {}, "-pi/2": {}}
for p in SYMBOLS:
    EXPRESSIONS.update({p: {p: 1}, "-"+p: {p: -1}, p+"/2": {p: Fraction(1, 2)}, "2*"+p: {p: 2}})
    for q in SYMBOLS:
        if p != q:
            EXPRESSIONS[p+"+"+q] = {p: 1, q: 1}
            EXPRESSIONS[p+"-"+q] = {p: 1, q: -1}


def _shape(slots, native):
    return {"binding_slots": slots.split(), "native_binding": list(SYMBOLS[:len(slots.split())]) if native else None}


CATALOG = {
    "qml-separable-kernel": {
        "summary": "One-feature overlap kernel block. Apply RX(-pi/4), RY(-first) for each encoding layer, then RY(second), RX(pi/4) for each layer. Read Z=2*Pr(0)-1. Derivatives are with respect to input features.",
        "structures": {s: _shape("first second", True) for s in ("one-layer", "two-layers")},
        "observables": ["Z"]},
    "qml-dressed-classifier": {
        "summary": "Published dressed quantum classifier circuit. Two input features encoded with H and RY, then one layer of trainable RY weights. Ring and product are the published entangling and separable model classes. Select one native Z output.",
        "structures": {s: _shape("feature0 feature1 weight0 weight1", True) for s in ("ring", "product")},
        "observables": ["ZI", "IZ"]},
    "qml-circuit-centric": {
        "summary": "Circuit-centric classifier quantum component. Amplitude-embed the normalized real feature [1,1]/sqrt(2), one or two tensor copies, then one native StronglyEntanglingLayers layer with Euler weights. Read Z on wire zero. Larger weight arrays need a declared affine slice.",
        "structures": {"one-copy": _shape("phi0 theta0 omega0", True),
                       "two-copies": _shape("phi0 theta0 omega0 phi1 theta1 omega1", False)},
        "observables": ["Z", "ZI"], "observable_by_structure": {"one-copy": ["Z"], "two-copies": ["ZI"]}},
    "qml-projected-heisenberg": {
        "summary": "Two-site Hamiltonian feature map from the projected quantum kernel. Initialize each spin by Rot(0,prep,0) then one step of IsingXX, IsingYY and IsingZZ at the same feature time. The two Euler preparation angles expose an explicit trainable specialization of the benchmark's fixed initialization; read one of its six original Pauli outputs.",
        "structures": {"one-step": _shape("prep0 prep1 feature", False)},
        "observables": ["XI","IX","YI","IY","ZI","IZ"]},
    "mqt-efficient-su2": {
        "summary": "Full two-qubit MQT Bench efficient SU(2) VQE ansatz. One Euler layer without entanglement (reps=0) or two layers separated by one native CX (reps=1). Native final bitstring measurement yields local-Z and parity observables.",
        "structures": {"reps-0": _shape("ry0 ry1 rz0 rz1", True),
                       "reps-1": _shape("ry0 ry1 rz0 rz1 ry0b ry1b rz0b rz1b", False)},
        "observables": ["ZI", "IZ", "ZZ"]},
    "mqt-simon": {
        "summary": "Complete four-qubit MQT Simon oracle with native two-bit hidden string. Augment the upstream input superposition with RY(prep0), RY(prep1) on the two INPUT wires immediately after their initial Hadamards. At both preparations zero recover the entire native circuit. Read an input bit or input parity.",
        "structures": {s: _shape("prep0 prep1", False) for s in ("secret-01","secret-10","secret-11")},
        "observables": ["ZIII", "IZII", "ZZII"]},
}


FILES = {
    "qml-separable-kernel": ("separable.py","d69c31634648763b2b674cc3663ba43c9a1f1cdca39b9d04536da07998812c08"),
    "qml-dressed-classifier": ("dressed_quantum_circuit.py","5e84eeffcd397ab66a153c7e55bda099e5ef0113dced7da16779deb4dbaa6dbb"),
    "qml-circuit-centric": ("circuit_centric.py","5288c3986f63c3ef5ebd2d2792f62ae209d90992e8d30222501361807b423875"),
    "qml-projected-heisenberg": ("projected_quantum_kernel.py","a7867610f803f53a9fcb1c83e8175f11575cfef530f7ffedc939e0761fc33e1c"),
    "mqt-efficient-su2": ("vqe_su2.py","5b8af05799346beb05827fc603900fd7416752ae9896fcf5152d982fec328a7e"),
    "mqt-simon": ("simon.py","c13c7c00432157a499cbdb6dfc9c25ba38d2428fd6b54bab78bb82b0ac20d83e"),
}
QML_REV = "95e5a07e8e9e75ba7e24e67fb32b030112a1309a"
MQT_REV = "766e136256bde436d2aa91c5fb984d2c9ac7f288"


@lru_cache(maxsize=1)
def _prior_circuit_keys():
    import json
    return set(json.loads((HERE / "output/prior_circuit_keys.json").read_text(encoding="utf8")))


def _contract(family, program):
    if family not in CATALOG or not isinstance(program, dict) or set(program) != {"structure","mode","binding","observable"}:
        raise ValueError("Unknown lineage or program fields")
    family_data = CATALOG[family]
    struct = program["structure"]
    if not isinstance(struct, str) or struct not in family_data["structures"]:
        raise ValueError("Unknown structure")
    spec = family_data["structures"][struct]
    allowed = family_data.get("observable_by_structure", {}).get(struct, family_data["observables"])
    if program["observable"] not in allowed:
        raise ValueError("Unsupported observable for this structure")
    binding = program["binding"]
    if not isinstance(binding, list) or len(binding) != len(spec["binding_slots"]):
        raise ValueError("Wrong number of benchmark slots")
    if any(not isinstance(b, str) or b not in EXPRESSIONS for b in binding):
        raise ValueError("Unsupported binding expression")
    active = {p for token in binding for p in EXPRESSIONS[token]}
    names = list(SYMBOLS[:len(active)])
    if not active or set(names) != active:
        raise ValueError("Use at least one coordinate and a contiguous prefix of x,y,z,w")
    expected = "native" if binding == spec["native_binding"] else "affine_slice"
    if program["mode"] != expected:
        raise ValueError("Program mode inconsistent with coordinate binding")
    return names


def _rotation(axis, wire, token, sign=1):
    from qgc.fixtures import gate
    result = gate("R"+axis,[wire], {p: str(sign*c) for p,c in EXPRESSIONS[token].items()})
    offsets = {"pi/2": Fraction(1,2), "-pi/2": Fraction(-1,2)}
    result["angle"]["offset_pi"] = str(sign*offsets.get(token, 0))
    return result


def _fixed(axis, wire, pi_multiple):
    from qgc.fixtures import gate
    result = gate("R"+axis,[wire])
    result["angle"]["offset_pi"] = pi_multiple
    return result


def _lower(family, program, names):
    from qgc.engine import validate_source
    from qgc.fixtures import gate, circuit
    struct, b, obs = program["structure"], program["binding"], program["observable"]
    h = lambda w: gate("H", [w])
    cx = lambda a,b: gate("CX", [a,b])
    gates = []
    if family == "qml-separable-kernel":
        depth = 1 if struct == "one-layer" else 2
        gates = ([_fixed("X",0,"-1/4"), _rotation("Y",0,b[0],-1)] * depth
                 + [_rotation("Y",0,b[1]), _fixed("X",0,"1/4")] * depth)
    elif family == "qml-dressed-classifier":
        for i in range(2):
            gates.extend([h(i), _rotation("Y",i,b[i])])
        gates.extend(_rotation("Y",i,b[2+i]) for i in range(2))
        if struct == "ring":
            gates.append(cx(0,1))
    elif family == "qml-circuit-centric":
        width = len(obs)
        gates = [h(i) for i in range(width)]
        for i in range(width):
            gates.extend(_rotation(axis,i,b[3*i+j]) for j,axis in enumerate("ZYZ"))
        if width == 2:
            gates.extend([cx(0,1),cx(1,0)])
    elif family == "qml-projected-heisenberg":
        gates = [_rotation("Y",i,b[i]) for i in range(2)]
        zz = [cx(0,1), _rotation("Z",1,b[2]), cx(0,1)]
        gates.extend([h(0),h(1), *zz,h(0),h(1)])
        gates.extend([_fixed("X",0,"1/2"),_fixed("X",1,"1/2"),*zz,_fixed("X",0,"-1/2"),_fixed("X",1,"-1/2")])
        gates.extend(zz)
    elif family == "mqt-efficient-su2":
        for start in range(0,len(b),4):
            if start:
                gates.append(cx(0,1))
            for i in range(2):
                gates.extend([_rotation("Y",i,b[start+i]), _rotation("Z",i,b[start+2+i])])
    elif family == "mqt-simon":
        gates = [h(0), h(1), _rotation("Y",0,b[0]), _rotation("Y",1,b[1]), cx(0,2), cx(1,3)]
        secret = struct[-2:]
        control = secret.index("1")
        gates.extend(cx(control,2+i) for i,char in enumerate(secret) if char == "1")
        gates.extend([h(0),h(1)])
    return validate_source(circuit(names, gates, obs))


def _bound(token, assignment):
    import math
    offset = {"pi/2": math.pi/2,"-pi/2": -math.pi/2}.get(token, 0)
    return offset + sum(float(coeff)*assignment[p] for p,coeff in EXPRESSIONS[token].items())


def _provenance(family):
    import importlib
    name, expected = FILES[family]
    if family.startswith("qml-"):
        path = HERE / "upstream/qml" / name
        revision, license_name = QML_REV, "Apache-2.0"
        source_url = f"https://github.com/XanaduAI/qml-benchmarks/blob/{revision}/src/qml_benchmarks/models/{name}"
    else:
        path = Path(importlib.import_module("mqt.bench.benchmarks."+Path(name).stem).__file__)
        if hashlib.sha256((HERE / "upstream/mqt" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Vendored upstream file digest changed for {name}")
        revision, license_name = MQT_REV, "MIT"
        source_url = f"https://github.com/munich-quantum-toolkit/bench/blob/{revision}/src/mqt/bench/benchmarks/{name}"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Upstream file digest changed for {name}")
    return path, {"source_url":source_url, "upstream_revision":revision,"upstream_file_sha256":expected,
                  "upstream_filename":name, "license":license_name}


def _qml_reference(family, struct, path):
    """Run the digest-checked benchmark circuit body with its original measurement."""
    import ast
    from types import SimpleNamespace
    import numpy as np
    import pennylane as qml
    class_name, method, fn, index = {
        "qml-separable-kernel": ("SeparableKernelClassifier","construct_circuit","qubit_circuit",0),
        "qml-dressed-classifier": ("DressedQuantumCircuitClassifier" + ("Separable" if struct == "product" else ""),
                                   "construct_model","circuit",0),
        "qml-circuit-centric": ("CircuitCentricClassifier","construct_model","circuit",0),
        "qml-projected-heisenberg": ("ProjectedQuantumKernel","construct_circuit","embedding",1),
    }[family]
    cls = next(t for t in ast.parse(path.read_text(encoding="utf8")).body if isinstance(t,ast.ClassDef) and t.name==class_name)
    member = next(t for t in cls.body if isinstance(t,ast.FunctionDef) and t.name==method)
    body = sorted((t for t in ast.walk(member) if isinstance(t,ast.FunctionDef) and t.name==fn), key=lambda t:t.lineno)[index]
    body.decorator_list = []
    self = SimpleNamespace(n_qubits_=1 if family == "qml-separable-kernel" or struct == "one-copy" else 2,
                           n_input_copies=2 if struct == "two-copies" else 1,
                           encoding_layers=2 if struct=="two-layers" else 1, n_layers=1,t=1,trotter_steps=1)

    def legacy_broadcast(unitary, *, wires, pattern):
        # PennyLane v0.34.0 templates/broadcast.py:wires_ring special-cases two wires.
        if unitary is not qml.CNOT or pattern != "ring" or list(wires) != [0,1]:
            raise ValueError("Unexpected legacy broadcast")
        unitary(wires=[0,1])

    shim = SimpleNamespace(**{**vars(qml), "broadcast": legacy_broadcast})
    scope = {"qml":shim, "self":self, "np":np, "jnp":np, "projector":np.diag([1.,0.])}
    exec(compile(ast.Module(body=[body],type_ignores=[]),str(path),"exec"),scope)
    if family == "qml-projected-heisenberg":
        top = next(t for t in member.body if isinstance(t,ast.FunctionDef) and t.name=="circuit")
        top.decorator_list = []
        exec(compile(ast.Module(body=[top],type_ignores=[]),str(path),"exec"),scope)
        fn = "circuit"
    src = qml.tape.make_qscript(scope[fn])
    width = self.n_qubits_
    device = qml.device("default.qubit", wires=width)

    def run(values, obs):
        if family == "qml-separable-kernel":
            args = (np.asarray(values),)
        elif family == "qml-dressed-classifier":
            args = ({"circuit_weights":np.array([values[2:]])}, np.asarray(values[:2]))
        elif family == "qml-circuit-centric":
            args = ({"weights":np.asarray(values).reshape(1,width,3)}, np.array([1.,1.])/np.sqrt(2))
        else:
            self.rotation_angles_ = np.array([[0.,values[0],0.],[0.,values[1],0.]])
            args = ([values[2]],)
        tape = src(*args)
        with_state = qml.tape.QuantumScript(tape.operations,[qml.state()])
        state, output = qml.execute((with_state,tape),device)
        if family == "qml-projected-heisenberg":
            number = output[CATALOG[family]["observables"].index(obs)]
        elif family == "qml-dressed-classifier":
            number = output[obs.index("Z")]
        elif family == "qml-separable-kernel":
            number = 2*output-1
        else:
            number = output
        matrix = None if family=="qml-circuit-centric" else qml.matrix(
            qml.tape.QuantumScript(tape.operations),wire_order=list(range(width)))
        return state, float(number), matrix
    return run


def _mqt_reference(family, struct):
    from mqt.bench.benchmarks import simon, vqe_su2
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Pauli, Operator, Statevector
    if family == "mqt-efficient-su2":
        native = vqe_su2.create_circuit(2,reps=int(struct[-1])).remove_final_measurements(inplace=False)
    else:
        native = simon.create_circuit(4,hidden_string=struct[-2:]).remove_final_measurements(inplace=False)

    def run(values, obs):
        if family == "mqt-efficient-su2":
            circuit = native.assign_parameters(values)
        else:
            circuit = QuantumCircuit(4)
            seen = False
            for inst in native.data:
                if inst.operation.name == "barrier":
                    if not seen:
                        circuit.ry(values[0],0)
                        circuit.ry(values[1],1)
                        seen = True
                    continue
                circuit.append(inst.operation,[native.find_bit(w).index for w in inst.qubits])
            if not seen:
                raise ValueError("Simon's native oracle boundary moved")
        matrix = Operator(circuit.reverse_bits()).data
        state = np.ascontiguousarray(matrix[:,0])
        return state, float(np.real(Statevector(state).expectation_value(Pauli(obs)))), matrix
    return run


def materialize(family, program):
    """Lower a validated proposal and check at four source-only points with the external constructor."""
    from benchmark_panel.build_external import compare, ir_matrix
    from benchmark_panel.select_groups import circuit_key
    from qgc.engine import oracle
    from qgc.sources import diagnostic_points
    names = _contract(family,program)
    ir = _lower(family,program,names)
    key = circuit_key(ir)
    history = _prior_circuit_keys()
    if key in history:
        raise ValueError("Circuit repeats a historical parent under canonical wire/coordinate relabelling")
    path, provenance = _provenance(family)
    qml_source = family.startswith("qml-")
    run = (_qml_reference(family,program["structure"],path) if qml_source
           else _mqt_reference(family,program["structure"]))
    checks = []
    for values in diagnostic_points(len(names)):
        assignment = dict(zip(names,values,strict=True))
        bindings = [_bound(b,assignment) for b in program["binding"]]
        state, expectation, matrix = run(bindings,program["observable"])
        compiled = ir_matrix(ir,assignment)
        error = abs(oracle(ir,assignment)[0] - expectation)
        if not error <= 1e-11:
            raise ValueError(f"Benchmark observable disagrees at {assignment}: {error}")
        checks.append({"assignment":assignment, "maximum_state_error":compare(compiled[:,0],state),
                       "maximum_matrix_error": None if matrix is None else compare(compiled,matrix),
                       "observable_error":error})
    scope = {
        "mqt-simon":"numeric benchmark with added trainable preparation",
        "qml-projected-heisenberg":"native feature with specialized trainable initialization",
        "qml-circuit-centric":"native trainable weights at fixed normalized input",
        "qml-dressed-classifier":"native trainable weights and encoded input features",
        "qml-separable-kernel":"native continuous input features; Z equals twice the overlap probability minus one",
        "mqt-efficient-su2":"native trainable variational weights",
    }[family]
    fully_native = program["mode"] == "native" and family in {"mqt-efficient-su2", "qml-circuit-centric"}
    source_origin = "external_native" if fully_native else "external_adapted"
    if fully_native:
        reason = ("All original trainable weights remain independent; the readout is a native measurement or an "
                  "expectation of a statistic of the native bitstring. Any input datum is fixed separately.")
    elif program["mode"] == "affine_slice":
        reason = f"Explicit local coordinate binding on the following benchmark contract: {scope}."
    elif family == "qml-dressed-classifier":
        reason = "The original weight and measurement roles remain intact; the two encoded input features are also differentiated."
    else:
        reason = "Differentiate the two native feature inputs and report the affine recoding Z = 2*Pr(0)-1."
    provenance.update(program=deepcopy(program), parameter_origin=scope, coordinate_mode=program["mode"],
                      source_origin_reason=reason,
                      source_novelty={"canonical_circuit_key_ignoring_readout":key,
                                      "distinct_prior_keys_checked":len(history),"matched_prior_key":False},
                      binding_slots=CATALOG[family]["structures"][program["structure"]]["binding_slots"],
                      constructor_scope=CATALOG[family]["summary"],
                      source_fidelity={"method":"upstream state and observable at source-only assignments; full unitary when available; global phase aligned",
                                       "tolerance":1e-11, "checks":checks},
                      software={"PennyLane":version("PennyLane"),"qiskit":version("qiskit"),"mqt.bench":version("mqt.bench")})
    if family=="qml-dressed-classifier" and program["structure"]=="ring":
        provenance["legacy_broadcast_reference"] = "https://github.com/PennyLaneAI/pennylane/blob/v0.34.0/pennylane/templates/broadcast.py"
    return {"family":family,"suite":"QML Benchmarks" if qml_source else "MQT Bench","source_origin":source_origin,
            "source_ir":ir, "provenance":provenance}


def audit_anchors():
    """Rebuild the archived examples and the accepted circuits without writing results."""
    import json
    from qgc.data import digest, read_rows

    def verify(family, saved, origin):
        record = materialize(family, saved["program"])
        replay = record["provenance"]
        if record["source_origin"] != origin or any(
            replay[k] != saved[k] for k in ("upstream_file_sha256", "source_novelty")
        ):
            raise ValueError(f"Source provenance changed for {family}")
        points = [r["assignment"] for r in replay["source_fidelity"]["checks"]]
        if len(points) != 4 or points != [r["assignment"] for r in saved["source_fidelity"]["checks"]]:
            raise ValueError(f"Unexpected diagnostic inputs for {family}")
        return record["source_ir"]

    output = HERE / "output"
    examples = json.loads((output / "anchor_checks.json").read_text(encoding="utf8"))["checks"]
    for row in examples:
        verify(row["family"], row, row["source_origin"])
    sources = {}
    for pair in read_rows(output / "fresh_pairs.jsonl"):
        key = pair["source_hash"]
        if key not in sources:
            sources[key] = verify(pair["source_family"], pair["provenance"], pair["source_origin"])
        if sources[key] != pair["source_contract"] or digest(sources[key]) != key:
            raise ValueError(f"Reconstructed source differs for {pair['pair_id']}")
    if len(examples) != 29 or len(sources) != 30:
        raise ValueError("Incomplete constructor audit")
    print(f"Verified {len(examples)} constructor examples and {len(sources)} distinct fresh sources at four inputs each.")


if __name__ == "__main__":
    audit_anchors()
