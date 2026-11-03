"""Tests for returning attention weights from ``audio_utils.models.blocks``.

``need_weights`` / ``return_attn`` exist so a training loss can act on the attention maps
themselves (e.g. penalising how much attention one group of frames pays to another).  That
only makes sense if the returned weights are the ones the output was actually built from:

* **Same output either way.**  Asking for the weights moves ``"dot"`` off SDPA onto an
  explicit softmax.  If the two paths disagreed, switching a loss on would change the model
  it is supposed to constrain.
* **The weights are a distribution over valid keys**: rows sum to 1, padded keys get 0.
* **Pre-dropout**: in training mode the rows still sum to 1, so a penalty never acts on a
  dropout sample.
"""
import pytest
import torch

from audio_utils.data.audio_batch import AudioBatch
from audio_utils.models.blocks import LayerConfig, RoPEAttention, SequenceBackbone

DIM, HEADS, HEAD_DIM, T = 32, 4, 8, 20


def _attention(attn_type, window=None, dropout=0.0, seed=0):
    torch.manual_seed(seed)
    return RoPEAttention(DIM, HEADS, HEAD_DIM, dropout=dropout, attn_type=attn_type,
                         attn_window=window)


def _padding(lengths, T=T):
    return torch.arange(T)[None, :] >= torch.tensor(lengths)[:, None]   # True = padding


@pytest.mark.parametrize("attn_type", ["dot", "l2"])
@pytest.mark.parametrize("window", [None, 3])
def test_asking_for_weights_does_not_change_the_output(attn_type, window):
    attn = _attention(attn_type, window).eval()
    x = torch.randn(2, T, DIM)
    kpm = _padding([T, 13])
    plain = attn(x, key_padding_mask=kpm)
    out, _ = attn(x, key_padding_mask=kpm, need_weights=True)
    valid = ~kpm
    torch.testing.assert_close(out[valid], plain[valid], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("attn_type", ["dot", "l2"])
def test_weights_are_a_distribution_over_valid_keys(attn_type):
    attn = _attention(attn_type).eval()
    kpm = _padding([T, 13])
    _, w = attn(torch.randn(2, T, DIM), key_padding_mask=kpm, need_weights=True)
    assert w.shape == (2, HEADS, T, T)
    torch.testing.assert_close(w.sum(-1), torch.ones(2, HEADS, T))
    assert w[1, :, :, 13:].abs().max() == 0


def test_a_window_zeroes_the_weights_outside_it():
    _, w = _attention("dot", window=2).eval()(torch.randn(1, T, DIM), need_weights=True)
    idx = torch.arange(T)
    outside = (idx[:, None] - idx[None, :]).abs() > 2
    assert w[0][:, outside].abs().max() == 0


def test_weights_are_taken_before_dropout():
    attn = _attention("dot", dropout=0.5).train()
    _, w = attn(torch.randn(2, T, DIM), need_weights=True)
    torch.testing.assert_close(w.sum(-1), torch.ones(2, HEADS, T))


def test_the_backbone_returns_one_map_per_block_and_the_same_features():
    torch.manual_seed(0)
    cfgs = [LayerConfig(DIM, HEAD_DIM)] * 2 + [LayerConfig(2 * DIM, HEAD_DIM)]
    backbone = SequenceBackbone(DIM, cfgs).eval()
    batch = AudioBatch(torch.randn(2, DIM, T), torch.tensor([T, 13]), 16_000)
    plain = backbone(batch)
    feats, weights = backbone(batch, return_attn=True)
    valid = ~batch.key_padding_mask
    torch.testing.assert_close(feats[valid], plain[valid], atol=1e-5, rtol=1e-5)
    assert [tuple(w.shape) for w in weights] == [
        (2, DIM // HEAD_DIM, T, T), (2, DIM // HEAD_DIM, T, T), (2, 2 * DIM // HEAD_DIM, T, T)
    ]


def test_gradients_flow_through_the_weights():
    attn = _attention("dot").train()
    _, w = attn(torch.randn(1, T, DIM), need_weights=True)
    w[..., :5].sum().backward()
    assert attn.qkv_proj.weight.grad.abs().sum() > 0
