"""close_device() must empty every cache of device tensors before the device closes: a reopened
device can reuse the python id, and a kernel built on a stale cached tensor segfaults."""
import sys
import types

import tt_atom.device as D
from tt_atom import rotation, so2


def test_close_device_clears_every_device_cache(monkeypatch):
    closed = []
    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(close_device=closed.append))
    caches = [rotation._SEL_CACHE, rotation._GROUP_CACHE, rotation._EXPAND_CACHE,
              rotation._ONES_BD, so2._RED_CACHE]
    assert all(any(c is r for r in D._DEVICE_CACHES) for c in caches)
    for c in caches:
        c["stale"] = object()
    D.close_device("dev")
    assert closed == ["dev"]
    assert not any(caches)


def test_close_paths_route_through_close_device():
    import inspect

    from tt_atom import ase_base, batch

    for mod in (ase_base, batch, D):
        src = inspect.getsource(mod).replace("def close_device", "")
        assert src.count("ttnn.close_device(") == (1 if mod is D else 0), mod.__name__
