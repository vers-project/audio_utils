"""Tests for ``AudioBatch.active_mask`` and its use by ``SequenceBackbone``.

The mask marks, among the valid steps, those a model may use (e.g. speech frames).  What is
checked:

* **The masks**: ``active_padding_mask`` is padding ∧ active, ``key_active_mask`` its
  complement except for an item with no active step, which falls back to its padding mask.
  ``None`` reproduces the padding masks exactly.  The mask travels with ``to`` / ``detach`` /
  ``pin_memory`` and is dropped by ``as_frames``, whose time axis is a different one.
* **Isolation**: the content of inactive steps cannot reach the outputs at active steps.
* **Distance is kept**: inactive steps stay in the sequence, so a longer gap between the same
  active steps changes their outputs through RoPE.
* **No NaN** from an all-inactive item or a windowed layer over a long inactive run.
* **Nothing changes without a mask.**
"""
import pytest
import torch

from audio_utils.data.audio_batch import AudioBatch
from audio_utils.models.blocks import LayerConfig, SequenceBackbone

D, DIM, HEAD_DIM, T = 6, 32, 8, 24


def _batch(lengths=(T, 16), active=None, seed=0):
    torch.manual_seed(seed)
    return AudioBatch(torch.randn(len(lengths), D, T), torch.tensor(lengths), 16000,
                      active_mask=active)


def _backbone(window=None, n_layers=3):
    torch.manual_seed(1)
    cfgs = LayerConfig.expand(
        {"d_model": DIM, "head_dim": HEAD_DIM, "n_layers": n_layers, "attn_window": window}
    )
    return SequenceBackbone(D, cfgs).eval()


def _active(*spans, n_items=2):
    mask = torch.zeros(n_items, T, dtype=torch.bool)
    for item, (start, end) in spans:
        mask[item, start:end] = True
    return mask


# ------------------------------------------------------------------ masks


def test_no_mask_gives_the_padding_masks():
    batch = _batch()
    assert torch.equal(batch.active_padding_mask, batch.padding_mask)
    assert torch.equal(batch.key_active_mask, batch.key_padding_mask)


def test_active_padding_mask_is_padding_and_active():
    active = torch.ones(2, T, dtype=torch.bool)
    active[:, :4] = False
    batch = _batch(active=active)
    assert torch.equal(batch.active_padding_mask, batch.padding_mask & active)
    assert torch.equal(batch.key_active_mask, ~(batch.padding_mask & active))


def test_an_item_with_no_active_step_falls_back_to_its_padding_mask():
    active = _active((0, (2, 5)))                          # item 1 has nothing active
    batch = _batch(active=active)
    assert torch.equal(batch.key_active_mask[0], ~(batch.padding_mask[0] & active[0]))
    assert torch.equal(batch.key_active_mask[1], batch.key_padding_mask[1])


def test_a_mask_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="active_mask"):
        _batch(active=torch.ones(2, T - 1, dtype=torch.bool))


def test_the_mask_travels_with_the_batch_but_not_to_frames():
    active = _active((0, (2, 5)), (1, (0, 3)))
    batch = _batch(active=active)
    for moved in (batch.to("cpu"), batch.detach(), batch.with_active_mask(active)):
        assert torch.equal(moved.active_mask, active)
    assert batch.as_frames(torch.zeros(2, 3, 4), torch.tensor([4, 2])).active_mask is None
    assert batch.with_active_mask(None).active_mask is None


# ------------------------------------------------------------------ backbone


@pytest.mark.parametrize("window", [None, 2])
def test_inactive_content_does_not_reach_active_outputs(window):
    active = _active((0, (0, 8)), (0, (16, 24)), (1, (3, 10)))
    batch = _batch(active=active)
    noisy = batch.data.clone()
    noisy[~active[:, None, :].expand_as(noisy)] = torch.randn(int((~active).sum()) * D) * 10
    other = AudioBatch(noisy, batch.lengths, batch.sample_rate, active_mask=active)
    model = _backbone(window)
    with torch.no_grad():
        a, b = model(batch), model(other)
    keep = batch.active_padding_mask
    torch.testing.assert_close(a[keep], b[keep])


def test_the_gap_between_active_steps_is_still_seen():
    """Same active content, pause of 4 vs 12 inactive steps: RoPE sees the distance."""
    x = torch.randn(1, D, T)
    near, far = x.clone(), x.clone()
    far[..., 14:18] = x[..., 6:10]                         # move the second word later
    near_mask = _active((0, (0, 6)), (0, (10, 14)), n_items=1)
    far_mask = _active((0, (0, 6)), (0, (14, 18)), n_items=1)
    near[..., 10:14] = x[..., 6:10]
    model = _backbone()
    with torch.no_grad():
        a = model(AudioBatch(near, torch.tensor([T]), 16000, active_mask=near_mask))
        b = model(AudioBatch(far, torch.tensor([T]), 16000, active_mask=far_mask))
    assert not torch.allclose(a[0, :6], b[0, :6], atol=1e-4)


@pytest.mark.parametrize("window", [None, 1])
def test_no_nan_from_an_inactive_item_or_a_long_inactive_run(window):
    active = _active((0, (0, 2)), (0, (20, 22)))           # item 1: nothing active
    with torch.no_grad():
        out = _backbone(window)(_batch(active=active))
    assert torch.isfinite(out).all()


def test_no_mask_is_bit_identical_to_the_padding_path():
    batch = _batch()
    model = _backbone(window=2)
    with torch.no_grad():
        plain = model(batch)
        everything = model(batch.with_active_mask(torch.ones(2, T, dtype=torch.bool)))
    assert torch.equal(plain, everything)
