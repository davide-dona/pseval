from collections.abc import Sequence

import numpy as np
import pysiglib
import torch

# Highest polynomial degree pySigLib's solver keeps on each cell of the PDE grid.
_SOLVER_ORDER = 8

# Upper bound on the grid cells of one solver call, which bounds its device memory. pySigLib
# allocates that memory itself, outside the share of the device each scoring process limits torch
# to, so only this bound leaves room for the other processes on the device.
_CHUNK_CELLS = 1 << 24


def pair_kernels(
    paths: Sequence[np.ndarray],
    left: np.ndarray,
    right: np.ndarray,
    *,
    device: torch.device,
) -> np.ndarray:
    """Return the unnormalized signature kernel of each pair of paths, with the linear static
    kernel.

    Pairs are solved by pySigLib's polynomial solver on `device`, in float64, in chunks of
    similar grid size. Each chunk is padded by repeating its paths' last points, which adds zero
    increments and leaves the kernel unchanged.

    Args:
        paths: The `[N, C]` points of each path.
        left: `[P]` index of each pair's first path.
        right: `[P]` index of each pair's second path.
        device: The device the solver runs on.

    Returns:
        `[P]` float64 kernel values in pair order.
    """
    # pySigLib reads one padded tensor per call, so the paths are held as one table of points,
    # path `d` being its `sizes[d]` rows from `starts[d]`, and each chunk is gathered from it.
    sizes = np.fromiter(map(len, paths), np.int64, len(paths))
    starts = np.cumsum(sizes) - sizes
    points = torch.from_numpy(np.concatenate(paths)).to(device, torch.float64)

    def padded(chosen: np.ndarray) -> torch.Tensor:
        width = np.arange(sizes[chosen].max())
        # [B, width] The row of each path read at each step, its last repeated past its end.
        positions = np.minimum(width[None, :], sizes[chosen, None] - 1)
        return points[torch.from_numpy(starts[chosen, None] + positions).to(device)]

    swap = sizes[left] < sizes[right]
    long, short = np.where(swap, right, left), np.where(swap, left, right)
    order = np.lexsort((sizes[short], sizes[long]))
    long, short = long[order], short[order]
    # A chunk [start, stop) fits when (stop - start) * rows**2 cells of its longest path fit
    # the budget. `latest[i]` is the earliest start a chunk ending at pair i may have, and it
    # strictly increases since rows only grow along the sorted pairs.
    capacity = _CHUNK_CELLS // sizes[long] ** 2
    latest = np.arange(1, len(order) + 1) - np.maximum(capacity, 1)
    values = np.empty(len(order))
    start = 0
    while start < len(order):
        stop = int(np.searchsorted(latest, start, side='right'))
        values[start:stop] = pysiglib.sig_kernel(
            padded(long[start:stop]),
            padded(short[start:stop]),
            method='polynomial',
            order=_SOLVER_ORDER,
        ).cpu()
        start = stop
    unsorted = np.empty(len(order))
    unsorted[order] = values
    return unsorted
