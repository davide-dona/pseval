from pseval._metrics.kernels import matrix as matrix_lib


def kernel_score(matrix: matrix_lib.KernelMatrix) -> float:
    """Return the fair kernel score, `1/2 mean_{i!=j} k(x_i, x_j) - mean_i k(x_i, y) + 1/2`.

    The constant makes the score of samples all equal to the observation zero under a normalized
    kernel. It equals `1 - mean_i k(x_i, y)` minus `kernel_spread`.

    Args:
        matrix: The normalized kernel matrix of at least two samples.
    """
    return 1.0 - float(matrix.to_observed.mean()) - kernel_spread(matrix)


def kernel_spread(matrix: matrix_lib.KernelMatrix) -> float:
    """Return the spread term of the fair kernel score, `1/2 (1 - mean_{i!=j} k(x_i, x_j))`.

    Args:
        matrix: The normalized kernel matrix of at least two samples.
    """
    between_samples = matrix.between_samples
    num_samples = len(between_samples)
    pair_sum = float(between_samples.sum()) - float(between_samples.trace())
    return 0.5 * (1.0 - pair_sum / (num_samples * (num_samples - 1.0)))
