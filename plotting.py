import numpy as np
import matplotlib.pyplot as plt

import numpy as np


def _cluster_ids(x, tol):
    """Label 1D values so that values within `tol` of their sorted neighbour share an id.

    Sorting and splitting on gaps avoids the edge case where plain rounding
    puts two nearly-identical floats into different bins.
    """
    order = np.argsort(x, kind="stable")
    xs = x[order]
    new_cluster = np.concatenate(([False], np.diff(xs) > tol))
    ids_sorted = np.cumsum(new_cluster)
    ids = np.empty(len(x), dtype=np.int64)
    ids[order] = ids_sorted
    return ids


def project2D(coords, vals, axes, tol=1e-9, rtol=0.0):
    """_summary_

    Args:
        coords (_type_): _description_
        vals (_type_): _description_
        axes (_type_): _description_
        tol (_type_, optional): _description_. Defaults to 1e-9.
        rtol (float, optional): _description_. Defaults to 0.0.

    Raises:
        ValueError: _description_
        ValueError: _description_
        ValueError: _description_

    Returns:
        _type_: _description_
    """
    coords = np.asarray(coords, dtype=float)
    vals = np.asarray(vals, dtype=float)
    if coords.ndim != 2:
        raise ValueError("coords must be 2D: (n_points, n_dims)")
    if len(vals) != len(coords):
        raise ValueError("vals and coords must have the same length")
    i, j = axes
    if i == j:
        raise ValueError("axes must be two different indices")

    x, y = coords[:, i], coords[:, j]

    def axis_tol(a):
        return max(tol, rtol * np.max(np.abs(a))) if len(a) else tol

    ix = _cluster_ids(x, axis_tol(x))
    iy = _cluster_ids(y, axis_tol(y))

    # Combine the two cluster ids into one key and group
    key = ix * (iy.max() + 1) + iy
    uniq, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.ravel()

    counts = np.bincount(inverse)
    avg = np.bincount(inverse, weights=vals) / counts
    xy = np.column_stack([
        np.bincount(inverse, weights=x) / counts,
        np.bincount(inverse, weights=y) / counts,
    ])
    return xy, avg, counts

