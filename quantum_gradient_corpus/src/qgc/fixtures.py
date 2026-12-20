import math


def angle(coefficients=None, offset_pi="0", offset_radians="0"):
    return {"coefficients": coefficients or {}, "offset_pi":offset_pi, "offset_radians":offset_radians}


def gate(op, wires, coefficients=None):
    result = {"op":op, "wires":list(wires)}
    if op.startswith("R"):
        result["angle"] = angle(coefficients)
    return result


def circuit(names, gates, observable):
    return {"n_qubits":len(observable), "parameters":list(names), "domains":{p:[-2*math.pi,2*math.pi] for p in names},
            "initial_state":"zero", "wire_order":"q0_most_significant", "gates":gates, "observable":observable}
