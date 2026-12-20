from fractions import Fraction
import numpy as np

ATOL = 1e-11


def ir_matrix(ir,point):
    """Apply primitive gates to every input basis vector in q0-MSB convention."""
    n=ir["n_qubits"]
    size=1<<n
    U=np.eye(size,dtype=complex)
    for g in ir["gates"]:
        op=g["op"]
        w=g["wires"][-1]
        mask=1<<(n-1-w)
        if op=="CX":
            ctrl=1<<(n-1-g["wires"][0])
            perm=[i^mask if i&ctrl else i for i in range(size)]
            U=U[perm]
            continue
        if op=="H":
            M=np.array([[1,1],[1,-1]])/np.sqrt(2)
        else:
            expr=g["angle"]
            angle=float(Fraction(expr["offset_pi"]))*np.pi+float(Fraction(expr["offset_radians"]))
            angle+=sum(float(Fraction(c))*point[k] for k,c in expr["coefficients"].items())
            cos,sin=np.cos(angle/2),np.sin(angle/2)
            if op=="RX": M=np.array([[cos,-1j*sin],[-1j*sin,cos]])
            elif op=="RY": M=np.array([[cos,-sin],[sin,cos]])
            elif op=="RZ": M=np.diag([np.exp(-1j*angle/2),np.exp(1j*angle/2)])
            else: raise ValueError(op)
        U=U.copy()
        for i in range(size):
            if i&mask:continue
            pair=[i,i|mask]
            U[pair]=M@U[pair]
    return U


def compare(generated,native):
    inner=np.vdot(native,generated)
    if abs(inner)<.5:raise ValueError("Source unitary disagrees")
    delta=float(np.max(np.abs(generated-(inner/abs(inner))*native)))
    if delta>ATOL:raise ValueError(f"Source fidelity failed: {delta}")
    return delta
