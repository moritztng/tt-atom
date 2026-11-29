"""ASE calculator for TensorNet on one TT device (energy and forces)."""
from __future__ import annotations

from ase.calculators.calculator import all_changes

from .ase_base import DeviceCalculator


class TensorNetCalculator(DeviceCalculator):
    implemented_properties = ["energy", "energies", "free_energy", "forces"]

    def __init__(self, bundle, device=None, device_id=0, layer_dtype=None, edge_dtype="bfloat16", trace=True,
                 trace_region_size=400_000_000, skin=0.5, **kwargs):
        """``bundle``: what ``tensornet.potential.export`` returns, or the path of one saved with torch.save. The host
        builds the geometry in float64 on every call; the network runs on the card in float32 (``layer_dtype`` sets the
        interaction layers' own dtype; ``edge_dtype`` is that of the [S, 9 U] edge traffic, bfloat16 as graded in
        docs/tensornet-port.md, None for float32 edges). The neighbour list is exact
        on every call and is rebuilt only once an atom has moved ``skin`` / 2 A since the last build."""
        from .tensornet.potential import Neighbours, load
        from .tensornet.tt_ops import runner
        import ttnn

        super().__init__(device=device, device_id=device_id, trace_region_size=trace_region_size if trace else 0, **kwargs)
        self.bundle = load(bundle)
        self.run = runner(self.device, self.bundle["w"], self.bundle["pair"].flatten(0, 1), self.bundle["units"], layer_dtype=layer_dtype,
                          edge_dtype=getattr(ttnn, edge_dtype) if isinstance(edge_dtype, str) else edge_dtype, trace=trace)
        self.neighbours = Neighbours(skin)

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        from .tensornet.potential import evaluate

        super().calculate(atoms, properties, system_changes)
        self._store_results(self.atoms, *evaluate(self.bundle, self.atoms, self.run, self.neighbours))
