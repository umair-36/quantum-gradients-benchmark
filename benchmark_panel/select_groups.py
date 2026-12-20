from qgc.data import canonical_source


def circuit_key(ir):
    return canonical_source({**ir,"observable":"I"*ir["n_qubits"]})
