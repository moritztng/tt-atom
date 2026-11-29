"""Export a matgl TensorNet potential to the plain-tensor bundle TensorNetCalculator reads (needs matgl, CPU only).

    python tools/export_tensornet_weights.py MODEL_DIR tensornet.pt --own

MODEL_DIR holds model.pt, state.pt and model.json. Pass --own for weights trained before matgl 3, such as
TensorNet-MatPES-PBE-v2025.1-PES from the matgl v1.3.0 tag: those sum each atom's radial weights onto its own
features, and they must be loaded with the matgl they were trained under (1.3) for the export to see the right model.
"""
import argparse
import os
import pathlib
import sys

os.environ.setdefault("DGLBACKEND", "pytorch")
import matgl  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tt_atom.tensornet import potential  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--own", action="store_true")
    args = ap.parse_args()
    matgl.set_default_dtype("float", 64)
    torch.save(potential.export(matgl.load_model(args.model).double(), own=args.own), args.out)
