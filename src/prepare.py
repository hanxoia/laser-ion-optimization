"""Read static numeric buffers from the verified Zenodo 7886359 Fig. 3 file."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
import pickletools
from urllib.request import urlopen

import numpy as np

URL = "https://zenodo.org/records/7886359/files/Fig3c_data.pickle?download=1"
EXPECTED = "7c58568362e47cff62837d3ab5b62f41332788cb6d898291145ad3c73e2a3921"


def buffers(blob: bytes):
    """Never execute the source pickle. This layout is specific to the pinned file."""
    if hashlib.sha256(blob).hexdigest() != EXPECTED:
        raise ValueError("Fig3c_data.pickle does not match the published snapshot")
    blocks = [np.frombuffer(arg, dtype="<f8") for op, arg, _ in pickletools.genops(blob)
              if op.name == "BYTEARRAY8"]
    if [len(b) for b in blocks] != [13, 11, 143, 143, 143, 143]:
        raise ValueError("Unexpected Fig. 3 buffer layout")
    # u[0], v[0] and I[3] in Fig3_plotting.py. All four image blocks are Fortran-order.
    z, astig, *images = blocks
    return z, astig, images


def export(blob: bytes) -> str:
    z, astig, images = buffers(blob)
    energy = images[3].reshape(11, 13, order="F")
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["point_id", "z_um", "astig_um", "energy_mev"])
    for row, v in enumerate(astig):
        for col, u in enumerate(z):
            writer.writerow([row * len(z) + col, f"{u:.1f}", f"{v:.1f}",
                             format(energy[row, col], ".17g")])
    return table.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Existing Fig3c_data.pickle")
    source.add_argument("--download", action="store_true", help="Read only the Zenodo file")
    parser.add_argument("--out", type=Path, default=Path("build/scan.csv"))
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    content = export(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(content.splitlines()) - 1} grid points to {args.out}")
