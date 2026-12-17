"""DTW: known-answer paths (identity, doubled frames), cost normalisation, time warping and
targets on the source axis.  Ported from the copies in vocal-intensity-conversion and
latent-ccgan, which this module replaces."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from audio_utils.alignment import cosine_dtw, targets_on_source_axis, warp_times


def _random_seq(n, d=8, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d))


def test_identical_sequences_cost_zero_on_diagonal():
    x = _random_seq(20)
    result = cosine_dtw(x, x)
    assert result.normalised_cost == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_array_equal(result.path, np.stack([np.arange(20)] * 2, axis=1))


def test_doubled_frames_recover_the_stretch():
    x = _random_seq(15)
    result = cosine_dtw(x, np.repeat(x, 2, axis=0), band_rad=0.5)
    assert result.normalised_cost == pytest.approx(0.0, abs=1e-9)
    for i, j in result.path:
        assert j // 2 == i
    assert result.path[0].tolist() == [0, 0] and result.path[-1].tolist() == [14, 29]


def test_normalised_by_n_plus_m():
    x, y = _random_seq(12, seed=1), _random_seq(17, seed=2)
    result = cosine_dtw(x, y)
    assert result.normalised_cost == pytest.approx(result.cost / (12 + 17))


def test_rejects_bad_shapes_and_empty_sequences():
    with pytest.raises(ValueError):
        cosine_dtw(_random_seq(5, d=8), _random_seq(5, d=4))
    with pytest.raises(ValueError):
        cosine_dtw(np.zeros((0, 8)), _random_seq(5))


def test_warp_identity_path_is_identity():
    path = np.stack([np.arange(10)] * 2, axis=1)
    t = np.array([0.0125, 0.05, 0.1013, 0.18])
    np.testing.assert_allclose(warp_times(path, t, 0.02, 0.0125), t)


def test_warp_doubled_path_doubles_time_from_first_centre():
    x = _random_seq(15)
    path = cosine_dtw(x, np.repeat(x, 2, axis=0), band_rad=0.5).path
    # The second sequence's centres are 2x denser: i -> mean(2i, 2i+1) = 2i + 0.5.
    t = 0.0125 + 0.02 * np.array([3.0, 7.5])
    expected = 0.0125 + 0.02 * (2 * np.array([3.0, 7.5]) + 0.5)
    np.testing.assert_allclose(warp_times(path, t, 0.02, 0.0125), expected)
    np.testing.assert_allclose(warp_times(path[:, [1, 0]], expected, 0.02, 0.0125), t)


def test_targets_recover_a_time_stretch():
    x = _random_seq(40)
    y = np.repeat(x, 2, axis=0)
    res = cosine_dtw(x, y, band_rad=None)
    targets = targets_on_source_axis(res.path, torch.from_numpy(y), len(x))
    assert torch.allclose(targets, torch.from_numpy(x))


def test_targets_average_the_frames_paired_with_each_source_frame():
    y = torch.tensor([[0.0], [2.0], [4.0]])
    path = np.array([[0, 0], [0, 1], [1, 2]])
    assert targets_on_source_axis(path, y, 2).tolist() == [[1.0], [4.0]]


def test_targets_refuse_a_path_that_does_not_span_both_sequences():
    with pytest.raises(ValueError):
        targets_on_source_axis(np.array([[0, 0], [1, 1]]), torch.zeros(3, 1), 2)
