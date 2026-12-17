"""Host-only check of the gather table behind the linear O(E) scatter-add (no card).

Every large-system edge->node aggregation (UMA, Orb, MACE, TensorNet) reads its per-node edge
lists from ``scatter.build_gather``; a wrong table drops or double-counts messages and corrupts
energies and forces. The real-weight goldens are small systems that take the dense one-hot path,
so this pins the table itself: summing the gathered rows must equal ``index_add_`` in float64,
including the bucketing case (sentinel = padded edge count, ``min_width`` floor) and nodes with
no edges.
"""
import numpy as np
import pytest
import torch

from tt_atom import scatter


def _segment_sum(msg, idx, N, sentinel=None, min_width=0):
    E = len(idx)
    flat, Dmax = scatter.build_gather(idx, N, E, sentinel=sentinel, min_width=min_width)
    sv = E if sentinel is None else sentinel
    padded = torch.zeros(sv + 1, msg.shape[1], dtype=msg.dtype)
    padded[:E] = msg                                   # rows E..sv are padding, sv is the zero row
    out = padded[torch.from_numpy(flat.astype(np.int64))].view(N, Dmax, -1).sum(1)
    return out, flat, Dmax


@pytest.mark.parametrize("sentinel_pad,min_width", [(0, 0), (37, 0), (37, 64)])
def test_gather_sum_matches_index_add(sentinel_pad, min_width):
    g = torch.Generator().manual_seed(0)
    N, E, W = 50, 46 * 48, 8                           # two nodes left without edges
    idx = torch.randint(0, N - 2, (E,), generator=g)
    msg = torch.randn(E, W, generator=g, dtype=torch.float64)
    sentinel = E + sentinel_pad if sentinel_pad else None
    out, flat, Dmax = _segment_sum(msg, idx, N, sentinel, min_width)
    ref = torch.zeros(N, W, dtype=torch.float64).index_add_(0, idx, msg)
    assert Dmax == max(int(torch.bincount(idx).max()), min_width)
    real = flat[flat != (sentinel or E)]
    assert sorted(real.tolist()) == list(range(E)), "each edge must appear exactly once"
    torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
    assert (out[N - 2:] == 0).all()
