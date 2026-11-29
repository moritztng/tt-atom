"""UMA on a ttnn without the fused_rotate op stops with a readable error before a device opens.
Device-free: the stock wheel is faked by hiding the experimental ops."""
import pathlib
import types

import pytest

from tt_atom import device as D
from tt_atom.calculator import TTAtomCalculator

BUNDLE = pathlib.Path(__file__).parent.parent / "examples" / "model_tiny_demo.npz"


@pytest.fixture
def experimental(monkeypatch):
    def fake(*ops):
        monkeypatch.setattr(D, "_CAP_CACHE", {})
        monkeypatch.setattr(D, "_experimental_ops",
                            lambda: types.SimpleNamespace(**{o: object() for o in ops}))
    return fake


@pytest.mark.parametrize("ops", [(), ("fused_gate", "fused_ln_bw"), ("fused_rotate",)])
def test_stock_ttnn_is_refused_before_the_device_opens(experimental, monkeypatch, ops):
    experimental(*ops)
    monkeypatch.setattr(D, "open_device", lambda *a, **k: pytest.fail("device opened"))
    with pytest.raises(RuntimeError, match="source tt-metal build with the fused_rotate op"):
        TTAtomCalculator(str(BUNDLE))


def test_source_build_passes_the_check(experimental):
    experimental("fused_rotate", "fused_rotate_gc")
    D.require_uma_kernels()


def test_missing_ttnn_is_refused(monkeypatch):
    monkeypatch.setattr(D, "_CAP_CACHE", {})
    monkeypatch.setattr(D, "_experimental_ops", lambda: None)
    with pytest.raises(RuntimeError, match="fused_rotate"):
        D.require_uma_kernels()
