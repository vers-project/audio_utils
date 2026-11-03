"""FrameGrid: where the frames of a framewise analysis sit on the sample axis."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameGrid:
    """Encodes the temporal frame mapping of a convolutional audio encoder.

    A codec with total stride S maps input sample i·S to output frame i.
    For a non-causal (symmetric) encoder the analysis centre of frame i is
    exactly i·hop_size.  For a causal encoder it is shifted right by
    hop_size // 2.

    Attributes
    ----------
    hop_size    : number of input samples between consecutive frame centres.
    sample_rate : sample rate of the input audio.
    causal      : whether the encoder is causal (left-padded only).
    """

    hop_size: int
    sample_rate: int
    causal: bool = False

    def __post_init__(self):
        # Caught at construction rather than in whichever property first divides
        # by it: an extractor that leaves either field unset produces a grid that
        # looks fine until something asks it for a duration.
        for field in ("hop_size", "sample_rate"):
            if getattr(self, field) is None:
                raise ValueError(
                    f"FrameGrid.{field} is None — the extractor that built this "
                    f"grid failed to resolve it."
                )

    @property
    def hop_duration_s(self) -> float:
        """Duration of one frame hop in seconds."""
        return self.hop_size / self.sample_rate

    @property
    def center_offset(self) -> int:
        """Sample offset from i*hop_size to the true centre of frame i."""
        return self.hop_size // 2 if self.causal else 0

    def frame_center(self, i: int) -> int:
        """Centre of frame i expressed in input samples."""
        return i * self.hop_size + self.center_offset

    def sample_to_frame(self, sample: int) -> int:
        """Nearest frame index for a given input sample position."""
        return round((sample - self.center_offset) / self.hop_size)

    def n_frames(self, n_samples: int) -> int:
        """Number of output frames produced from n_samples input samples.

        Uses floor division, which matches the behaviour of a strided
        convolution without output padding.
        """
        return n_samples // self.hop_size
