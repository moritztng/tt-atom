"""``OrbCalculator`` refuses a bundle that is not a weight export (a test golden) with a message
naming the right entry points, before a device opens. Device-free."""
import numpy as np
import pytest

from tools.npz_atomic import config_array
from tt_atom import device as D
from tt_atom.orb_calculator import OrbCalculator

GOLDEN_CFG = dict(latent_dim=256, num_message_passing_steps=5, edge_embed_size=128,
                  node_embed_size=256, lmax=3, num_bases=8, outer_product_with_cutoff=True,
                  checkpoint="orb-v3-conservative-inf-omat", task="omat",
                  has_charge_spin_cond=False)


@pytest.mark.parametrize("extra, named", [({}, "cutoff or max_num_neighbors"),
                                          ({"cutoff": 6.0}, "no max_num_neighbors")])
def test_golden_bundle_is_refused_before_the_device_opens(tmp_path, monkeypatch, extra, named):
    path = tmp_path / "golden.npz"
    np.savez(path, config=config_array({**GOLDEN_CFG, **extra}))
    monkeypatch.setattr(D, "open_device", lambda *a, **k: pytest.fail("device opened"))
    with pytest.raises(ValueError, match=named) as e:
        OrbCalculator(path)
    assert "tools/export_orb_weights.py" in str(e.value)
