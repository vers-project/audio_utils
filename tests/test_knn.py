import pytest
import torch
import torch.nn.functional as F

from audio_utils.knn import FramePool, load_frame_pool


def brute_force(pool, query, k, valid=None):
    sims = F.normalize(query, dim=-1) @ F.normalize(pool, dim=-1).T
    if valid is not None:
        sims = sims.masked_fill(~valid, float("-inf"))
    return pool[sims.topk(k, dim=-1).indices].mean(dim=1)


def test_regress_matches_brute_force_with_mask():
    g = torch.Generator().manual_seed(0)
    pool, query = torch.randn(300, 16, generator=g), torch.randn(40, 16, generator=g)
    valid = torch.rand(300, generator=g) > 0.3
    got = FramePool(pool, dtype=torch.float32).regress(query, k=4, valid=valid, chunk_size=7)
    torch.testing.assert_close(got, brute_force(pool, query, 4, valid))


def test_query_equal_to_pool_frame_with_k1_returns_it():
    pool = torch.randn(50, 8)
    torch.testing.assert_close(FramePool(pool, dtype=torch.float32).regress(pool[:5], k=1), pool[:5])


def test_too_few_valid_frames_raises():
    with pytest.raises(ValueError):
        FramePool(torch.randn(10, 4)).regress(torch.randn(2, 4), k=4, valid=torch.arange(10) < 3)


def test_load_frame_pool_concatenates_files_and_labels(tmp_path):
    a, b = torch.randn(6, 4), torch.randn(3, 4)
    torch.save({"frames": a.half(), "lengths": [6], "ids": ["u1"], "labels": torch.arange(6.)}, tmp_path / "a.pt")
    torch.save({"frames": b.half(), "lengths": [3], "ids": ["u2"], "labels": torch.arange(3.)}, tmp_path / "b.pt")
    pool = load_frame_pool(tmp_path)
    assert len(pool) == 9
    torch.testing.assert_close(pool.labels, torch.tensor([0., 1, 2, 3, 4, 5, 0, 1, 2]))
