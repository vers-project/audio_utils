"""Dynamic time warping between two feature sequences, and what to do with the path.

Aligns two readings of the same sentence frame by frame — one whispered and one normal, or
one speaker at two vocal efforts — so that a frame of one is paired with the frame said at
the same moment of the other, whatever the two look like: the path is monotone and visits
every frame of both readings.  Nearest-neighbour matching, by contrast, picks the frames that
*look* most alike, which fails when the two readings differ in voice quality.

Local cost: 1 − cosine similarity.  Step pattern: symmetric (diagonal weight 2, horizontal
and vertical weight 1), so the weights along any monotone path sum to about N + M and
``normalised_cost`` is comparable across pairs of different lengths.  A Sakoe-Chiba band
(``band_rad``, a fraction of the shorter sequence, librosa's convention) keeps the path near
the diagonal.  Checked against MFA word/phone boundaries on AVID (WavLM-Base+ features).

Requires the ``alignment`` extra (librosa).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DTWResult:
    """``path``: (L, 2) int array of (i, j) index pairs, start to end, monotone."""

    path: np.ndarray
    cost: float
    normalised_cost: float


def cosine_cost_matrix(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """(N, D), (M, D) → (N, M) matrix of 1 − cos(x_i, y_j)."""
    xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)
    yn = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), eps)
    return 1.0 - xn @ yn.T


def cosine_dtw(x: np.ndarray, y: np.ndarray, band_rad: float | None = 0.25) -> DTWResult:
    """Align ``x`` (N, D) and ``y`` (M, D); ``band_rad=None`` disables the band."""
    import librosa

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"expected (N, D) and (M, D) arrays, got {x.shape} and {y.shape}.")
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        raise ValueError("cannot align an empty sequence.")

    accumulated, path = librosa.sequence.dtw(
        C=cosine_cost_matrix(x, y),
        step_sizes_sigma=np.array([[1, 1], [0, 1], [1, 0]]),
        weights_mul=np.array([2.0, 1.0, 1.0]),
        global_constraints=band_rad is not None,
        band_rad=0.25 if band_rad is None else band_rad,
    )
    cost = float(accumulated[-1, -1])
    return DTWResult(path=path[::-1].copy(), cost=cost, normalised_cost=cost / (n + m))


def warp_times(path: np.ndarray, times_s: np.ndarray, hop_s: float,
               offset_s: float = 0.0) -> np.ndarray:
    """Map instants of the first sequence onto the second through a DTW path.

    Frame ``k`` is centred at ``offset_s + k * hop_s``.  Each path pair becomes a point
    (centre of i, centre of j); the j centres matched to one i are averaged, and the
    points are joined linearly.  Instants before the first / after the last centre are
    clamped to the end points.  Swap the path's columns to map the other way.
    """
    path = np.asarray(path)
    i_unique, inverse = np.unique(path[:, 0], return_inverse=True)
    j_mean = np.bincount(inverse, weights=path[:, 1]) / np.bincount(inverse)
    return np.interp(np.asarray(times_s, dtype=np.float64),
                     offset_s + hop_s * i_unique, offset_s + hop_s * j_mean)


def targets_on_source_axis(path: np.ndarray, target, n_source: int):
    """(n_source, D) tensor: for each source frame i, the mean of the target frames paired with i.

    The output lives on the source's time axis, so a frame-wise map source → output keeps
    the source's timing.  Every source frame appears in a DTW path, so no row is empty.
    ``target`` is a (M, D) torch tensor; the result has its dtype and device.
    """
    import torch

    path_t = torch.as_tensor(np.asarray(path), dtype=torch.long, device=target.device)
    i, j = path_t[:, 0], path_t[:, 1]
    if int(i.max()) != n_source - 1 or int(j.max()) != target.shape[0] - 1:
        raise ValueError("the path does not span both sequences")
    sums = torch.zeros(n_source, target.shape[1], dtype=target.dtype, device=target.device)
    sums.index_add_(0, i, target[j])
    counts = torch.bincount(i, minlength=n_source).to(target.dtype)
    return sums / counts[:, None]
