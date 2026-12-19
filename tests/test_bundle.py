"""``NpzBundle``, the loader both weight families subclass, reads back what the exporters write:
the JSON header through ``tools.npz_atomic`` and the ``w@`` arrays. Device-free."""
import numpy as np

from tools.npz_atomic import config_array, savez_atomic
from tt_atom.bundle import NpzBundle


def test_npz_bundle_reads_back_what_the_exporter_wrote(tmp_path):
    cfg = {"latent_dim": 256, "task": "omat", "cutoff": 6.0}
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    path = savez_atomic(tmp_path / "b", config=config_array(cfg), **{"w@lin.weight": w})
    b = NpzBundle.load(path)
    assert b.config == cfg
    assert b.has("w@lin.weight") and not b.has("w@missing")
    assert set(b.weights) == {"lin.weight"} and np.array_equal(b.weights["lin.weight"].numpy(), w)
