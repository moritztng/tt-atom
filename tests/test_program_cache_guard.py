"""program_cache_for clears the ttnn program cache only when the input shape signature changes."""
import sys
import types

from tt_atom import device as D


class FakeDevice:
    def __init__(self):
        self.clears = 0

    def disable_and_clear_program_cache(self):
        self.clears += 1

    def enable_program_cache(self):
        pass


def test_clears_only_on_signature_change(monkeypatch):
    synced = []
    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(synchronize_device=synced.append))
    dev, other = FakeDevice(), FakeDevice()
    for sig in [(8, 100), (8, 100), (8, 132), (8, 132), (8, 100)]:
        D.program_cache_for(dev, sig)
    D.program_cache_for(other, (8, 132))  # first signature on a device never clears
    assert dev.clears == 2 and other.clears == 0
    assert synced == [dev, dev]


def test_clear_device_caches_resets_signature(monkeypatch):
    synced = []
    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(synchronize_device=synced.append))
    dev = FakeDevice()
    D.program_cache_for(dev, ("a", 1))
    D.clear_device_caches()
    # After close_device() / clear_device_caches(), a reopened device at the same id starts fresh.
    D.program_cache_for(dev, ("b", 2))
    assert dev.clears == 0 and synced == []


def test_traced_engines_guard_before_capture():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "tt_atom"
    for rel, tag in [
        ("trace.py", '"uma_trace"'),
        ("orb_trace.py", '"orb_trace"'),
        ("tensornet/tt_ops.py", '"tensornet_trace"'),
        ("mace/tt_model.py", '"mace_trace"'),
    ]:
        src = (root / rel).read_text()
        guard_pos = src.index(f"program_cache_for(")
        tag_pos = src.index(tag)
        capture_pos = src.index("begin_trace_capture(")
        assert guard_pos < tag_pos < capture_pos, f"{rel}: guard must precede begin_trace_capture"
    # TensorNet must release any live trace before clearing the program cache / capturing a new shape.
    tn_src = (root / "tensornet/tt_ops.py").read_text()
    rel_pos = tn_src.index("release_trace(")
    guard_pos = tn_src.index("program_cache_for(")
    cap_pos = tn_src.index("begin_trace_capture(")
    assert rel_pos < guard_pos < cap_pos, "tensornet/tt_ops.py: release_trace must precede program_cache_for"
