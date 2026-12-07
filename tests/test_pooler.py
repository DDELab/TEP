"""Properties the paper relies on. Run with: python -m pytest tests/"""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tep.pooler import TEP  # noqa: E402
from tep.data import pad_bags  # noqa: E402


def _model(dim=33):
    torch.manual_seed(0)
    return TEP(dim=dim, depth=2, heads=2, dim_head=8, mlp_dim=32, dropout=0.0).eval()


def test_permutation_invariance():
    m, x = _model(), torch.randn(1, 7, 33)
    perm = torch.randperm(7)
    assert torch.allclose(m.score(x), m.score(x[:, perm]), atol=1e-5)


def test_single_logit_output():
    m = _model()
    assert m(torch.randn(4, 6, 33)).shape == (4,)


def test_any_bag_size():
    m = _model()
    for n in (1, 2, 64, 300):
        assert m.score(torch.randn(n, 33)).shape == (1,)


def test_padding_mask_matches_single_bag():
    m = _model()
    bags = [torch.randn(n, 33) for n in (2, 5, 9)]
    single = torch.cat([m.score(b) for b in bags])            # one bag at a time, no mask
    x, mask = pad_bags(bags)
    batched = m.score(x, mask)                                # padded batch with mask
    assert torch.allclose(single, batched, atol=1e-5)


def test_padding_without_mask_differs():
    """Sanity check that the mask actually matters."""
    m = _model()
    bags = [torch.randn(2, 33), torch.randn(9, 33)]
    x, mask = pad_bags(bags)
    assert not torch.allclose(m.score(x, mask), m.score(x), atol=1e-4)


def test_srnet_rejects_wrong_channels():
    import pytest
    from tep.srnet import SRNet
    with pytest.raises(ValueError):
        SRNet(in_chans=1).eval().features(torch.rand(1, 3, 32, 32))
    with pytest.raises(ValueError):
        SRNet(in_chans=3).eval().features(torch.rand(1, 1, 32, 32))
