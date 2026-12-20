"""Common original-coordinate numerical adjudication for both challenge strata."""
import numpy as np
from benchmark_panel import candidates  # Initializes the repository-local qgc import path.
from qgc import engine


def classify(source, point, observed_value, observed_gradient):
    expected_value, expected_gradient = engine.oracle(source, point)
    gradient = np.asarray(observed_gradient, dtype=float)
    tol = engine.TOLERANCES
    result = dict(expected_value=expected_value, expected_gradient=expected_gradient, support_status="supported",
                  observed_value=None, observed_gradient=None, forward_status="unchecked", derivative_status="unchecked",
                  confirmation_status="unchecked", label="execution_error", oracle_version="primitive-tangent-v1",
                  evidence_scope="numerical_instance", tolerances=tol.copy())
    if gradient.shape != np.shape(expected_gradient) or not np.isfinite(observed_value) or not np.all(np.isfinite(gradient)):
        result["error_type"] = "nonfinite_or_unexpected_output_shape"
        return result
    value_ratio = abs(observed_value-expected_value)/tol["value_atol"]
    scale = tol["gradient_atol"] + tol["gradient_rtol"]*np.abs(expected_gradient)
    gradient_ratio = float(np.max(np.abs(gradient-expected_gradient)/scale))
    result.update(observed_value=float(observed_value), observed_gradient=gradient.tolist(),
                  forward_status="agree" if value_ratio<=1 else "disagree",
                  derivative_status="agree" if gradient_ratio<=1 else "disagree",
                  confirmation_status="tangent_reference", label="preserved")
    if max(value_ratio, gradient_ratio) < 0.5:
        return result

    independent_value, independent_gradient = engine.high_precision_reference(source, point)
    result["independent_check"] = dict(method="60-digit gate-occurrence shifts",
                                       value=independent_value, gradient=independent_gradient)
    if (abs(independent_value-expected_value)>1e-12
            or max(abs(np.subtract(independent_gradient, expected_gradient)))>1e-11):
        result.update(label="inconclusive", confirmation_status="references_disagree")
    elif min(abs(value_ratio-1), abs(gradient_ratio-1)) < 0.02:
        result.update(label="inconclusive", confirmation_status="numerical_margin")
    else:
        label = "forward_mismatch" if value_ratio>1 else "silent_gradient_mismatch" if gradient_ratio>1 else "preserved"
        result.update(label=label, confirmation_status="independent_reference_agrees")
    return result
