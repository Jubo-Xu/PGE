"""One evaluation instance = one folder under experiments/data/<protocol>/<name>/:

    meta.json            protocol, name, generator command, DEM table (below)
    circuit.stim         flattened noisy circuit (sampling)
    dem.dem              raw flattened hyperedge DEM (PGE, Tesseract, BP-OSD)
    postselect.json      only when the protocol has postselection
    dem_<x>.dem          derived DEMs listed by postselect.json

meta.json "dems" maps a DEM name to {file, n_detectors, ...}; "raw" is always
present, derived entries are copied from postselect.json with their
requires_mask / default_mask.  Every run selects a DEM and a mask by name.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import stim

from . import paths
from .postselect import Postselect
from parity_matrix_construct_jit import round_index_from_DEM   # noqa: E402 (paths.PGE_JIT)

META = "meta.json"


class Instance:
    def __init__(self, dir: pathlib.Path):
        self.dir = pathlib.Path(dir)
        self.meta = json.loads((self.dir / META).read_text())
        self.protocol: str = self.meta["protocol"]
        self.name: str = self.meta["name"]
        self._circuit = None
        self._dems: dict[str, stim.DetectorErrorModel] = {}
        self._postselect = None

    # ---- locating ----------------------------------------------------
    @classmethod
    def load(cls, ref: str | pathlib.Path, data_root: pathlib.Path = paths.DATA) -> "Instance":
        """``ref`` is an instance folder, or ``<protocol>/<name>`` under
        ``data_root``, or a bare name searched across all protocols."""
        p = pathlib.Path(ref)
        if (p / META).exists():
            return cls(p)
        if (data_root / p / META).exists():
            return cls(data_root / p)
        hits = [d for d in data_root.glob(f"*/{ref}") if (d / META).exists()]
        if len(hits) == 1:
            return cls(hits[0])
        raise FileNotFoundError(
            f"no instance {str(ref)!r} under {data_root}" if not hits else
            f"{str(ref)!r} is ambiguous: {[str(h) for h in hits]}")

    @property
    def label(self) -> str:
        return f"{self.protocol}/{self.name}"

    # ---- contents ----------------------------------------------------
    @property
    def circuit(self) -> stim.Circuit:
        if self._circuit is None:
            self._circuit = stim.Circuit.from_file(str(self.dir / self.meta["circuit"]["file"]))
        return self._circuit

    @property
    def dem_names(self) -> list[str]:
        return list(self.meta["dems"])

    def dem(self, name: str = "raw") -> stim.DetectorErrorModel:
        if name not in self._dems:
            if name not in self.meta["dems"]:
                raise KeyError(f"{self.label}: no DEM {name!r}; available {self.dem_names}")
            f = self.dir / self.meta["dems"][name]["file"]
            self._dems[name] = stim.DetectorErrorModel.from_file(str(f))
        return self._dems[name]

    @property
    def postselect(self) -> Postselect:
        if self._postselect is None:
            f = self.meta.get("postselect")
            self._postselect = (Postselect.load(self.dir / f) if f
                                else Postselect.none(self.n_detectors))
        return self._postselect

    @property
    def n_detectors(self) -> int:
        return int(self.meta["dems"]["raw"]["n_detectors"])

    @property
    def n_observables(self) -> int:
        return int(self.meta["dems"]["raw"]["n_observables"])

    @property
    def total_rounds(self) -> int:
        return int(self.meta["dems"]["raw"]["total_rounds"])

    # ---- creation ----------------------------------------------------
    @classmethod
    def create(cls, protocol: str, generate_args: list[str],
               data_root: pathlib.Path = paths.DATA, force: bool = False,
               exist_ok: bool = False) -> "Instance":
        """Run the protocol's generate.py into data_root/<protocol>/<name>/, then its
        postselect.py if any, and write meta.json.  ``exist_ok`` loads an existing
        instance with the same generator args (different args raise); ``force`` overwrites."""
        proto_dir = paths.PROTOCOLS / protocol
        gen = proto_dir / "generate.py"
        if not gen.exists():
            raise FileNotFoundError(f"no generator {gen}")
        if any(a in ("--out-dir", "--no-dem") for a in generate_args):
            raise ValueError("--out-dir and --no-dem are managed by Instance.create")

        with tempfile.TemporaryDirectory(prefix="pge_make_instance_") as tmp:
            tmp = pathlib.Path(tmp)
            subprocess.run([sys.executable, str(gen), *generate_args, "--out-dir", str(tmp)],
                           check=True)
            stims = list((tmp / "stim_circuit").glob("*.stim"))
            if len(stims) != 1:
                raise RuntimeError(f"generator wrote {len(stims)} circuits, expected 1")
            name = stims[0].stem
            inst_dir = pathlib.Path(data_root) / protocol / name
            if inst_dir.exists():
                if exist_ok and not force:
                    inst = cls(inst_dir)
                    if inst.meta["generate"]["args"] != list(generate_args):
                        raise FileExistsError(
                            f"{inst_dir} exists but was generated with "
                            f"{inst.meta['generate']['args']}, not {list(generate_args)}")
                    return inst
                if not force:
                    raise FileExistsError(f"{inst_dir} exists (use force to overwrite)")
                shutil.rmtree(inst_dir)
            inst_dir.mkdir(parents=True)
            shutil.move(str(stims[0]), inst_dir / "circuit.stim")
            shutil.move(str(tmp / "stim_dem" / f"{name}.dem"), inst_dir / "dem.dem")

        circuit = stim.Circuit.from_file(str(inst_dir / "circuit.stim"))
        dem = stim.DetectorErrorModel.from_file(str(inst_dir / "dem.dem"))
        _, total_rounds = round_index_from_DEM(dem)
        meta = {
            "protocol": protocol,
            "name": name,
            "created": datetime.date.today().isoformat(),
            "generate": {"script": str(gen.relative_to(paths.REPO)),
                         "args": list(generate_args)},
            "circuit": {"file": "circuit.stim", "n_qubits": circuit.num_qubits,
                        "n_detectors": circuit.num_detectors,
                        "n_observables": circuit.num_observables},
            "dems": {"raw": {"file": "dem.dem", "n_detectors": dem.num_detectors,
                             "n_observables": dem.num_observables,
                             "n_faults": sum(1 for i in dem if i.type == "error"),
                             "total_rounds": int(total_rounds)}},
            "postselect": None,
        }

        ps_script = proto_dir / "postselect.py"
        if ps_script.exists():
            subprocess.run([sys.executable, str(ps_script), str(inst_dir / "circuit.stim"),
                            str(inst_dir / "dem.dem"), "--out", str(inst_dir)], check=True)
            ps_doc = json.loads((inst_dir / "postselect.json").read_text())
            meta["postselect"] = "postselect.json"
            for dname, entry in ps_doc.get("dems", {}).items():
                if dname == "raw":
                    raise ValueError("postselect.json may not redefine the raw DEM")
                meta["dems"][dname] = dict(entry)

        (inst_dir / META).write_text(json.dumps(meta, indent=1) + "\n")
        return cls(inst_dir)
