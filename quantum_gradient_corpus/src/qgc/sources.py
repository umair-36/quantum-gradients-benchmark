import math

LIMIT = 2 * math.pi


def diagnostic_points(size):
    # Fixed import-only checks on source semantics, independent of candidate behavior.
    return [[0.0] * size, [LIMIT if i % 2 else -LIMIT for i in range(size)],
            [0.31 - 0.47 * i for i in range(size)], [1.19 - 0.61 * i for i in range(size)]]
