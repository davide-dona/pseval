from suffixeval.probabilistic._metrics.kernels import matrix as matrix_lib


def kernel_score(matrix: matrix_lib.KernelMatrix) -> float:
    """Return the fair kernel score, `1/2 mean_{i!=j} k(x_i, x_j) - mean_i k(x_i, y) + 1/2`.

    The constant makes the score of samples all equal to the observation zero under a normalized
    kernel. It equals `1 - mean_i k(x_i, y)` minus `kernel_spread`, so one sample is scored as a
    point forecast, `1 - k(x, y)`.

    Args:
        matrix: The normalized kernel matrix of at least one sample.
    """
    return 1.0 - float(matrix.to_observed.mean()) - kernel_spread(matrix)


def kernel_spread(matrix: matrix_lib.KernelMatrix) -> float:
    """Return the spread term of the fair kernel score, `1/2 (1 - mean_{i!=j} k(x_i, x_j))`, or
    zero for one sample, which is a point forecast.

    Args:
        matrix: The normalized kernel matrix of at least one sample.
    """
    between_samples = matrix.between_samples
    num_samples = len(between_samples)
    # One sample has no pair i != j: it is a point mass, whose spread is zero.
    if num_samples == 1:
        return 0.0
    pair_sum = float(between_samples.sum()) - float(between_samples.trace())
    return 0.5 * (1.0 - pair_sum / (num_samples * (num_samples - 1.0)))
