#!/usr/bin/env python
"""Postselection masks and the matchable DEM of a cultivation instance.

Three nested masks and the one derived DEM, picked by name by the experiments:

    protocol        the detectors the protocol itself post-selects (annotation
                    missing or -9, the upstream rule); 20 on cultivation_d3d9
    matcher_hidden  + both detectors of every single-basis two-detector error that
                    flips the observable (clipped out of the matching graph)
    full            + the ablated colour-code detectors (red X, green Z checks);
                    upstream's ``postselected_detectors``, 26 on d3d9
    dem_matchable.dem   upstream's desaturation matching DEM without its gap
                    detector; virtual pair detectors appended (pad samples with
                    zeros); valid under at least ``matcher_hidden``

Masks never change a DEM; only the matcher needs the derived one.

    python postselect.py stim_circuit/<name>.stim stim_dem/<name>.dem --out <dir>

writes ``<dir>/postselect.json`` and ``<dir>/dem_matchable.dem``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import stim

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # common
import common                           # noqa: E402

MASK_NAMES = ("protocol", "matcher_hidden", "full")

_ANNOTATION_INDEX = 4        # coord[4] of a cultivation detector
_ANNOTATION_POSTSELECT = -9  # upstream's "postselect this detector" marker
_BASES = "XXXZZZXZ"          # upstream decoding of the annotation
_COLORS = "rgbrgb__"


def _import_upstream():
    common._import_gen()                       # puts upstream/src on sys.path
    from cultiv._decoding import _desaturation_sampler as ds   # noqa: E402
    import sinter                                              # noqa: E402
    return ds, sinter


def masks(dem: stim.DetectorErrorModel) -> dict[str, list[int]]:
    """The three nested masks from the DEM (mirrors ``CompiledDesaturationSampler.from_task``)."""
    dem = dem.flattened()
    coords = dem.get_detector_coordinates()
    protocol: set[int] = set()
    visible: set[int] = set()
    basis: dict[int, str] = {}
    for d in range(dem.num_detectors):
        c = coords[d]
        if len(c) <= _ANNOTATION_INDEX or c[_ANNOTATION_INDEX] == _ANNOTATION_POSTSELECT:
            protocol.add(d)
            basis[d] = "!"
            continue
        a = int(c[_ANNOTATION_INDEX])
        basis[d] = _BASES[a]
        if (_COLORS[a] == "r" and _BASES[a] == "X") or (_COLORS[a] == "g" and _BASES[a] == "Z"):
            visible.add(d)

    hidden = set(protocol)
    for inst in dem:
        if inst.type != "error":
            continue
        dets: set[int] = set()
        flips = False
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {int(t.val)}           # a detector named twice cancels
            elif t.is_logical_observable_id():
                flips = not flips
        if flips and len(dets) == 2 and len({basis[d] for d in dets}) == 1:
            hidden |= dets

    return {
        "protocol": sorted(protocol),
        "matcher_hidden": sorted(hidden),
        "full": sorted(hidden | visible),
    }


def strip_obs_detector(gap_dem: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """Inverse of upstream ``_dem_with_obs_detector``: drop the last detector
    (the gap observable detector) and its mention in every error."""
    obs_det = gap_dem.num_detectors - 1
    out = stim.DetectorErrorModel()
    for inst in gap_dem:
        if inst.type == "error":
            targets = [t for t in inst.targets_copy()
                       if not (t.is_relative_detector_id() and t.val == obs_det)]
            out.append("error", inst.args_copy(), targets)
        elif inst.type == "detector" and any(t.val == obs_det for t in inst.targets_copy()):
            continue
        else:
            out.append(inst)
    return out


def matchable_dem(circuit: stim.Circuit, dem: stim.DetectorErrorModel
                  ) -> tuple[stim.DetectorErrorModel, frozenset[int]]:
    """Upstream's matching DEM without the gap detector, plus upstream's
    postselected set (returned so the caller can cross-check ``full``)."""
    ds, sinter = _import_upstream()
    task = sinter.Task(circuit=circuit, detector_error_model=dem.flattened())
    sampler = ds.CompiledDesaturationSampler.from_task(task)
    return strip_obs_detector(sampler.gap_dem), sampler.postselected_detectors


def write(circuit: stim.Circuit, dem: stim.DetectorErrorModel,
          out_dir: pathlib.Path) -> pathlib.Path:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dem = dem.flattened()
    m = masks(dem)
    mdem, upstream_full = matchable_dem(circuit, dem)
    if set(m["full"]) != set(upstream_full):
        raise RuntimeError("full mask disagrees with upstream postselected_detectors")

    mdem_path = out_dir / "dem_matchable.dem"
    mdem.to_file(str(mdem_path))
    n_virtual = mdem.num_detectors - dem.num_detectors
    doc = {
        "protocol": "magic_state_cultivation",
        "n_detectors": dem.num_detectors,
        "masks": {
            "protocol": {
                "detectors": m["protocol"],
                "note": "detectors the protocol post-selects (annotation missing or -9)"},
            "matcher_hidden": {
                "detectors": m["matcher_hidden"],
                "note": "protocol + both detectors of single-basis 2-detector "
                        "observable-flipping errors; clipped from the matching graph"},
            "full": {
                "detectors": m["full"],
                "note": "matcher_hidden + ablated colour-code detectors (red X, green Z); "
                        "upstream postselected_detectors"},
        },
        "dems": {
            "matchable": {
                "file": mdem_path.name,
                "n_detectors": mdem.num_detectors,
                "n_virtual": n_virtual,
                "requires_mask": "matcher_hidden",
                "default_mask": "full",
                "note": "upstream desaturation matching DEM without the gap detector; "
                        f"pad samples with {n_virtual} zero columns"},
        },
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
    print(f"{path}: {sizes}; matchable DEM {doc['dems']['matchable']['n_detectors']} detectors")


if __name__ == "__main__":
    main()
