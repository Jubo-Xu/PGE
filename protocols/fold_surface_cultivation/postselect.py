#!/usr/bin/env python
"""Postselection mask of a fold-transversal cultivation instance.

The protocol discards a shot when any injection or logical-check detector fires;
the released circuits mark them as the authors' gap sampler does: no coordinates,
or a positive fourth coordinate (``generate.py`` gives the coordinate-less ones
that flag, so both forms are accepted).

    protocol    the detectors the protocol post-selects (26 on f3, 78 on f5)

No derived DEM (the authors' matching DEM is not ported); PGE, Tesseract and
BP-OSD run on the raw hyperedge DEM under any mask.

    python postselect.py stim_circuit/<name>.stim stim_dem/<name>.dem --out <dir>

writes ``<dir>/postselect.json``.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import stim

MASK_NAMES = ("protocol",)
_FLAG_INDEX = 3


def postselected(coords: list[float]) -> bool:
    """The published rule: no coordinates, or a positive flag at index 3."""
    return len(coords) == 0 or (len(coords) > _FLAG_INDEX and coords[_FLAG_INDEX] > 0)


def masks(dem: stim.DetectorErrorModel) -> dict[str, list[int]]:
    coords = dem.get_detector_coordinates()
    protocol = sorted(d for d in range(dem.num_detectors) if postselected(coords.get(d, [])))
    return {"protocol": protocol}


def write(circuit: stim.Circuit, dem: stim.DetectorErrorModel,
          out_dir: pathlib.Path) -> pathlib.Path:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dem = dem.flattened()
    if circuit.num_detectors != dem.num_detectors:
        raise ValueError("circuit and DEM disagree on the detector count")
    m = masks(dem)
    doc = {
        "protocol": "fold_surface_cultivation",
        "n_detectors": dem.num_detectors,
        "masks": {
            "protocol": {
                "detectors": m["protocol"],
                "note": "injection and logical-check detectors the protocol post-selects "
                        "(no coordinates in the source, or coordinate 3 > 0)"},
        },
        "dems": {},
    }
    json_path = out_dir / "postselect.json"
    json_path.write_text(json.dumps(doc, indent=1) + "\n")
    return json_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("circuit", type=pathlib.Path)
    ap.add_argument("dem", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    circuit = stim.Circuit.from_file(str(args.circuit))
    dem = stim.DetectorErrorModel.from_file(str(args.dem))
    path = write(circuit, dem, args.out)
    doc = json.loads(path.read_text())
    sizes = ", ".join(f"{k} {len(v['detectors'])}" for k, v in doc["masks"].items())
    print(f"{path}: {sizes}")


if __name__ == "__main__":
    main()
