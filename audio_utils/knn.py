"""kNN-VC matching over latent frames: replace each query frame by the mean of its ``k``
cosine-nearest frames in a pool of real frames.

Baas, van Niekerk, Kamper, "Voice Conversion With Just Nearest Neighbors", Interspeech 2023
(``k = 4``; kNN-VC's *prematched* HiFi-GAN is trained on such 4-frame means).

Frame-pool directory format (written by the projects' pool encoders, read by
:func:`load_frame_pool`): one ``<name>.pt`` per group of utterances (e.g. per speaker), each a
dict with ``frames`` (N, D) float16, ``lengths`` (frames per utterance), ``ids`` (one id per
utterance) and optionally ``labels`` (N,) float, a per-frame scalar (e.g. a calibrated level)
that callers can use to restrict the pool with :meth:`FramePool.regress`'s ``valid`` mask.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

_CHUNK = 2 ** 20


class FramePool:
    """A large matching pool held once, L2-normalised, for repeated kNN-VC matching.

    The pool is normalised once and stored in ``dtype`` (float16 halves the memory of a pool of
    millions of frames); the ranking is computed in that precision, the returned means in
    float32 from the raw frames. ``labels`` (optional, (N,)) travel with the frames.
    """

    def __init__(self, frames: Tensor, dtype: torch.dtype = torch.float16, labels: Tensor | None = None):
        if labels is not None and labels.shape[0] != frames.shape[0]:
            raise ValueError(f"{labels.shape[0]} labels for {frames.shape[0]} frames")
        self.frames = frames.to(dtype)
        self.unit = torch.cat([F.normalize(c.float(), dim=-1).to(dtype) for c in frames.split(_CHUNK)])
        self.labels = None if labels is None else labels.to(frames.device)

    def __len__(self) -> int:
        return self.frames.shape[0]

    @torch.no_grad()
    def regress(self, query: Tensor, k: int = 4, valid: Tensor | None = None, chunk_size: int = 512) -> Tensor:
        """(T, D) query -> (T, D) means of the ``k`` nearest pool frames; ``valid`` (N,) bool
        restricts the selectable frames."""
        if (len(self) if valid is None else int(valid.sum())) < k:
            raise ValueError(f"fewer than k={k} selectable frames")
        q = F.normalize(query.to(self.unit.device).float(), dim=-1).to(self.unit.dtype)
        out = []
        for start in range(0, q.shape[0], chunk_size):
            sims = q[start:start + chunk_size] @ self.unit.T
            if valid is not None:
                sims = sims.masked_fill(~valid.to(sims.device), float("-inf"))
            idx = sims.topk(k, dim=-1).indices
            out.append(self.frames[idx].float().mean(dim=1))
        return torch.cat(out, dim=0)


def load_frame_pool(directory: str | Path, device: str | torch.device = "cpu",
                    dtype: torch.dtype = torch.float16) -> FramePool:
    """Every ``*.pt`` of a frame-pool directory as one :class:`FramePool` on ``device``."""
    files = sorted(Path(directory).glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"no *.pt frame files in {directory}")
    parts = [torch.load(f, map_location="cpu") for f in files]
    frames = torch.cat([p["frames"] for p in parts]).to(device)
    labels = None
    if all("labels" in p for p in parts):
        labels = torch.cat([torch.as_tensor(p["labels"]).float() for p in parts])
    return FramePool(frames, dtype=dtype, labels=labels)
