"""FrameGrid: frame centres, nearest-frame lookup and frame counts."""
from __future__ import annotations

import pytest

from audio_utils.data.frame_grid import FrameGrid


def test_non_causal_frame_i_is_centred_on_i_hops():
    grid = FrameGrid(hop_size=320, sample_rate=16_000)
    assert [grid.frame_center(i) for i in range(3)] == [0, 320, 640]


def test_causal_centres_are_shifted_by_half_a_hop():
    grid = FrameGrid(hop_size=320, sample_rate=16_000, causal=True)
    assert grid.center_offset == 160
    assert [grid.frame_center(i) for i in range(3)] == [160, 480, 800]


@pytest.mark.parametrize("causal", [False, True])
def test_sample_to_frame_inverts_frame_center(causal):
    grid = FrameGrid(hop_size=320, sample_rate=16_000, causal=causal)
    assert all(grid.sample_to_frame(grid.frame_center(i)) == i for i in range(50))


def test_sample_to_frame_rounds_to_the_nearest_centre():
    grid = FrameGrid(hop_size=320, sample_rate=16_000)
    assert grid.sample_to_frame(159) == 0
    assert grid.sample_to_frame(161) == 1


def test_n_frames_is_floor_division_by_the_hop():
    grid = FrameGrid(hop_size=320, sample_rate=16_000)
    assert grid.n_frames(32_000) == 100
    assert grid.n_frames(32_319) == 100
    assert grid.n_frames(319) == 0


def test_hop_duration():
    assert FrameGrid(hop_size=320, sample_rate=16_000).hop_duration_s == pytest.approx(0.02)


@pytest.mark.parametrize("field", ["hop_size", "sample_rate"])
def test_unresolved_field_is_refused_at_construction(field):
    kwargs = {"hop_size": 320, "sample_rate": 16_000, field: None}
    with pytest.raises(ValueError, match=field):
        FrameGrid(**kwargs)
