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
