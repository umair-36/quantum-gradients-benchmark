"""Portable canonical records and atomic checkpoints."""
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def packed(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_response(text):
    def pairs(items):
        obj = {}
        for name,value in items:
            if name in obj:
                raise ValueError("duplicate JSON field")
            obj[name] = value
        return obj
    def constant(_):
        raise ValueError("nonfinite JSON literal")
    if not isinstance(text,str) or len(text)>500_000:
        raise ValueError("response outside length bound")
    try:
        return json.loads(text,object_pairs_hook=pairs,parse_constant=constant)
    except RecursionError as err:
        raise ValueError("excessive JSON nesting") from err


def digest(obj):
    return hashlib.sha256(packed(obj).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="."+path.name+"-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save(path, obj):
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def write_rows(path, rows):
    write_text(path, "".join(packed(x)+"\n" for x in rows))


def keyed(path, updates, key):
    values = {x[key]: x for x in read_rows(path)}
    for item in updates:
        values[item[key]] = item
    write_rows(path, values.values())


def canonical_source(source):
    """Ignore wire relabelling, parameter naming and representation of rationals.

    Sort independent operations into a canonical topological order on each wire mapping.
    Preserve original parameter order as a contract in exports, but deduplicate renamed
    and permuted coordinates while selecting independent parents.
    """
    from fractions import Fraction
    from itertools import permutations
    variants = []
    n = source["n_qubits"]
    names = source["parameters"]
    # Sorting coefficient columns identifies parameter permutations without enumerating them.
    for wires in permutations(range(n)):
        observable = ["I"]*n
        for w, char in enumerate(source["observable"]):
            observable[wires[w]] = char
        layers = []
        last = [-1]*n
        for gate in source["gates"]:
            mapped = tuple(wires[w] for w in gate["wires"])
            level = max(last[w] for w in mapped)+1
            if level == len(layers):
                layers.append([])
            for w in mapped:
                last[w] = level
            layers[level].append((mapped, gate))
        ordered = [(ws, g) for layer in layers for ws, g in sorted(layer, key=lambda e:e[0])]
        # Each parameter is characterized by its coefficient column and domain.
        columns = sorted((tuple(str(Fraction(g.get("angle", {}).get("coefficients", {}).get(p,0)))
                         for _,g in ordered), tuple(source["domains"][p])) for p in names)
        gates = [(ws,g["op"],str(Fraction(g.get("angle",{}).get("offset_radians",0))),
                 str(Fraction(g.get("angle",{}).get("offset_pi",0)))) for ws,g in ordered]
        variants.append(packed([observable, gates, columns]))
    return hashlib.sha256(min(variants).encode()).hexdigest()

