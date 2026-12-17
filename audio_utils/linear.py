"""Sufficient statistics of a frame-wise linear regression, and closed-form ridge fits.

For input features x (P) and targets y (Q), every affine map ``y_hat = x W + b`` is judged by
its summed squared error, which depends on the data only through

    G   = sum [x, 1]^T [x, 1]     (P+1, P+1)   includes n and sum x
    C   = sum [x, 1]^T y          (P+1, Q)     includes sum y
    syy = sum ||y||^2

so millions of aligned frames reduce to two matrices per group (a speaker, a split), and the
error of any map on any group is exact without revisiting a frame:
``sse = tr(A^T G A) - 2 tr(A^T C) + syy`` with ``A = [W; b]``. Statistics of disjoint frame
sets add.

The features need not be the raw latent: a conditioned map builds them, e.g.
``[x, Δx, Δ²x, Δ, Δ²]`` for a map whose matrix depends polynomially on a per-frame condition
Δ. Fits that use a subset of those columns (lower degrees) come from the same accumulation
through :meth:`Moments.select`.

Used for LinearVC-style maps (Kamper et al., Interspeech 2025) in the WavLM latent space.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


@dataclass
class Moments:
    gram: Tensor      # (P+1, P+1) float64, last row/column = the constant
    cross: Tensor     # (P+1, Q)   float64
    syy: Tensor       # ()         float64

    @classmethod
    def zeros(cls, in_dim: int, out_dim: int | None = None,
              device: torch.device | str = "cpu") -> "Moments":
        out_dim = in_dim if out_dim is None else out_dim
        f64 = dict(dtype=torch.float64, device=device)
        return cls(torch.zeros(in_dim + 1, in_dim + 1, **f64),
                   torch.zeros(in_dim + 1, out_dim, **f64), torch.zeros((), **f64))

    @property
    def in_dim(self) -> int:
        return self.gram.shape[0] - 1

    @property
    def out_dim(self) -> int:
        return self.cross.shape[1]

    @property
    def dim(self) -> int:
        """Square case (P == Q) only: the common dimension."""
        if self.in_dim != self.out_dim:
            raise ValueError(f"in_dim {self.in_dim} != out_dim {self.out_dim}")
        return self.out_dim

    @property
    def n(self) -> int:
        return int(round(self.gram[-1, -1].item()))

    @property
    def mean_x(self) -> Tensor:
        return self.gram[-1, :-1] / self.gram[-1, -1]

    @property
    def mean_y(self) -> Tensor:
        return self.cross[-1] / self.gram[-1, -1]

    def add(self, x: Tensor, y: Tensor) -> None:
        """Accumulate (N, P) inputs ``x`` and their (N, Q) targets ``y``."""
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or x.shape[1] != self.in_dim \
                or y.shape[1] != self.out_dim:
            raise ValueError(f"expected (N, {self.in_dim}) and (N, {self.out_dim}) tensors, "
                             f"got {tuple(x.shape)}, {tuple(y.shape)}")
        ones = torch.ones(len(x), 1, dtype=self.gram.dtype, device=self.gram.device)
        x1 = torch.cat([x.to(self.gram), ones], 1)
        y = y.to(self.gram)
        self.gram += x1.T @ x1
        self.cross += x1.T @ y
        self.syy += (y * y).sum()

    def select(self, columns) -> "Moments":
        """The moments of the regression on input columns ``columns`` only (constant kept)."""
        idx = torch.as_tensor(list(columns) + [self.in_dim], device=self.gram.device)
        return Moments(self.gram[idx][:, idx].clone(), self.cross[idx].clone(), self.syy.clone())

    def __add__(self, other: "Moments") -> "Moments":
        return Moments(self.gram + other.gram, self.cross + other.cross, self.syy + other.syy)

    def to(self, device) -> "Moments":
        return Moments(self.gram.to(device), self.cross.to(device), self.syy.to(device))

    def save(self, path: str | Path) -> None:
        torch.save({"gram": self.gram.cpu(), "cross": self.cross.cpu(), "syy": self.syy.cpu()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Moments":
        return cls(**torch.load(path, map_location="cpu"))

    def sse(self, weight: Tensor, bias: Tensor) -> float:
        """Summed squared error of ``y_hat = x weight + bias`` over the accumulated frames."""
        a = torch.cat([weight, bias[None]], 0).to(self.gram)
        return float((a * (self.gram @ a)).sum() - 2 * (a * self.cross).sum() + self.syy)

    def mse(self, weight: Tensor, bias: Tensor) -> float:
        """Mean squared error per frame and per output dimension."""
        return self.sse(weight, bias) / (self.n * self.out_dim)


def sum_moments(items: list[Moments]) -> Moments:
    if not items:
        raise ValueError("nothing to sum")
    out = items[0]
    for m in items[1:]:
        out = out + m
    return out


def ridge(m: Moments, alpha: float, penalised=None, prior: Tensor | None = None
          ) -> tuple[Tensor, Tensor]:
    """``argmin ||Y - X W - b||^2 + lam ||(W - W0)[penalised]||^2``; returns ``(W, b)``.

    ``penalised``: input columns whose rows of W are penalised (default all; the bias never
    is). ``prior`` W0 (P, Q): what the penalty shrinks towards (default 0; the identity for a
    map that should default to "no change" when P == Q). ``lam = alpha * mean diag(Sxx)`` over
    the penalised columns, so ``alpha`` is scale-free.
    """
    p = m.in_dim
    cols = torch.arange(p) if penalised is None else torch.as_tensor(list(penalised))
    diag = torch.diagonal(m.gram)[:p]
    lam = alpha * diag[cols].mean()
    pen = torch.zeros(p + 1, dtype=m.gram.dtype, device=m.gram.device)
    pen[cols.to(m.gram.device)] = lam
    cross = m.cross
    if prior is not None:
        a0 = torch.cat([prior.to(m.gram), torch.zeros(1, m.out_dim, dtype=m.gram.dtype,
                                                       device=m.gram.device)], 0)
        cross = cross - m.gram @ a0
    a = torch.linalg.solve(m.gram + torch.diag(pen), cross)
    if prior is not None:
        a = a + a0
    return a[:p], a[p]
