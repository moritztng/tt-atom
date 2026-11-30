"""``ttnn.concat`` below rank 4 is lifted in tt-atom, at its real axis (``device.guard_concat``)."""
import types

import numpy as np
import pytest

from tt_atom import device as D


def _stub():
    calls = []

    def concat(tensors, dim=0, **kw):
        assert all(t.ndim == 4 for t in tensors)
        calls.append(dim)
        return np.concatenate(tensors, axis=dim)

    tt = types.SimpleNamespace(
        concat=concat,
        unsqueeze_to_4D=lambda t: t.reshape((1,) * (4 - t.ndim) + t.shape),
        reshape=lambda t, shape: t.reshape(shape),
    )
    D.guard_concat(tt)
    return tt, calls


@pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 3, 5), (1, 2, 3, 5)])
def test_every_call_reaches_ttnn_at_rank_4(shape):
    tt, calls = _stub()
    rng = np.random.default_rng(0)
    parts = [rng.standard_normal(shape) for _ in range(3)]
    for dim in range(-len(shape), len(shape)):
        assert np.array_equal(tt.concat(parts, dim=dim), np.concatenate(parts, axis=dim))
        assert calls[-1] == (dim if len(shape) == 4 else dim % len(shape) + 4 - len(shape))  # rank 4 passes through


def test_guard_installs_once():
    tt, _ = _stub()
    wrapped = tt.concat
    D.guard_concat(tt)
    assert tt.concat is wrapped


@pytest.mark.parametrize("first", ["rank2", "rank4"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_rank2_and_rank4_dim1_do_not_share_a_program(device, first, dtype):
    """The colliding pair, both orders: [N, U] x3 at dim 1 and [1, 1, N, U] x3 at dim 1."""
    import torch
    import ttnn

    n, u = 64 + 32 * (first == "rank4"), 48 + 16 * (dtype == "bfloat16")  # shapes no other case has cached
    host = [torch.randn(n, u, generator=torch.Generator().manual_seed(i)) for i in range(3)]
    dev = [ttnn.from_torch(h, dtype=getattr(ttnn, dtype), layout=ttnn.TILE_LAYOUT, device=device) for h in host]
    dev4 = [ttnn.reshape(t, (1, 1, n, u)) for t in dev]
    cases = {
        "rank2": lambda: (ttnn.concat(dev, dim=1), torch.cat(host, dim=1)),
        "rank4": lambda: (ttnn.concat(dev4, dim=1), torch.cat([h[None, None] for h in host], dim=1)),
    }
    for name in (first, "rank4" if first == "rank2" else "rank2"):
        got, want = cases[name]()
        got = ttnn.to_torch(got).float()
        assert got.shape == want.shape
        assert (got - want).norm() / want.norm() < (1e-2 if dtype == "bfloat16" else 1e-3), name
