"""Moments + ridge: exact recovery, exact errors from moments, column selection, priors."""
from __future__ import annotations

import pytest
import torch

from audio_utils.linear import Moments, ridge, sum_moments


def _data(n=500, p=6, q=4, noise=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, p, generator=g, dtype=torch.float64)
    w = torch.randn(p, q, generator=g, dtype=torch.float64)
    b = torch.randn(q, generator=g, dtype=torch.float64)
    y = x @ w + b + noise * torch.randn(n, q, generator=g, dtype=torch.float64)
    return x, y, w, b


def test_unpenalised_ridge_recovers_an_affine_map_and_zero_error():
    x, y, w, b = _data()
    m = Moments.zeros(6, 4)
    m.add(x[:200], y[:200])
    m.add(x[200:], y[200:])
    w_hat, b_hat = ridge(m, 0.0)
    torch.testing.assert_close(w_hat, w)
    torch.testing.assert_close(b_hat, b)
    assert m.mse(w_hat, b_hat) == pytest.approx(0.0, abs=1e-12)   # cancellation in tr(A^T G A) - 2 tr(A^T C) + syy


def test_error_from_moments_equals_error_on_frames():
    x, y, _, _ = _data(noise=0.3)
    m = Moments.zeros(6, 4)
    m.add(x, y)
    w = torch.randn(6, 4, dtype=torch.float64)
    b = torch.randn(4, dtype=torch.float64)
    direct = ((x @ w + b - y) ** 2).sum().item()
    assert m.sse(w, b) == pytest.approx(direct, rel=1e-10)


def test_select_equals_accumulating_the_selected_columns():
    x, y, _, _ = _data(noise=0.1)
    full, part = Moments.zeros(6, 4), Moments.zeros(3, 4)
    full.add(x, y)
    part.add(x[:, [0, 2, 5]], y)
    sel = full.select([0, 2, 5])
    torch.testing.assert_close(sel.gram, part.gram)
    torch.testing.assert_close(sel.cross, part.cross)


def test_sum_and_add_are_the_same_statistics():
    x, y, _, _ = _data()
    a, b, both = Moments.zeros(6, 4), Moments.zeros(6, 4), Moments.zeros(6, 4)
    a.add(x[:100], y[:100])
    b.add(x[100:], y[100:])
    both.add(x, y)
    torch.testing.assert_close(sum_moments([a, b]).gram, both.gram)


def test_strong_penalty_shrinks_to_the_prior_and_spares_unpenalised_columns():
    x, y, _, _ = _data(p=4, q=4, noise=0.1)
    m = Moments.zeros(4, 4)
    m.add(x, y)
    w, _ = ridge(m, 1e9, prior=torch.eye(4, dtype=torch.float64))
    torch.testing.assert_close(w, torch.eye(4, dtype=torch.float64), atol=1e-6, rtol=0)
    w_free, _ = ridge(m, 0.0)
    w_part, _ = ridge(m, 1e9, penalised=[0, 1])
    assert w_part[:2].abs().max() < 1e-6
    assert (w_part[2:] - w_free[2:]).abs().max() > 1e-3      # still fitted, not shrunk


def test_save_load_round_trip(tmp_path):
    x, y, _, _ = _data()
    m = Moments.zeros(6, 4)
    m.add(x, y)
    m.save(tmp_path / "m.pt")
    back = Moments.load(tmp_path / "m.pt")
    torch.testing.assert_close(back.cross, m.cross)
    assert back.in_dim == 6 and back.out_dim == 4 and back.n == 500
