"""Samples of an instance's circuit: one append-only stream per (instance, seed),
grown in chunks, shared by every PGE and decoder run on it.

    runs/<protocol>/<name>/samples/s<seed>/
        meta.json      instance, seed, chunk_shots, n_detectors, n_observables,
                       circuit_sha256, created  (fixed at creation)
        chunk<k>.npz   shots [k*chunk_shots, (k+1)*chunk_shots):
                       dets (chunk_shots, ceil(n_det/8)) uint8, bit-packed little-endian
                       obs  (chunk_shots, ceil(n_obs/8)) uint8, same packing

Chunk k = stim's detector sampler with seed ``seed + k`` and exactly ``chunk_shots``
shots, so growing never changes a stored shot; a cell holds one stream per chunk
size (equal sizes would share chunks).  Every consumer works on "the first n shots
of stream <seed>", key ``s<seed>_n<n>``.  Sampling is never postselected.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib

import numpy as np

from . import paths
from .instance import Instance


def sample_key(seed: int, shots: int) -> str:
    return f"s{seed}_n{shots}"


def circuit_sha256(inst: Instance) -> str:
    return hashlib.sha256((inst.dir / inst.meta["circuit"]["file"]).read_bytes()).hexdigest()


def _unpack(packed: np.ndarray, count: int) -> np.ndarray:
    return np.unpackbits(packed, axis=1, bitorder="little", count=count).astype(bool)


class Samples:
    """A stream of samples, viewed as its first ``n`` shots (default: all stored)."""

    def __init__(self, dir: pathlib.Path, n: int | None = None):
        self.dir = pathlib.Path(dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.seed = int(self.meta["seed"])
        self.chunk_shots = int(self.meta["chunk_shots"])
        self.n_detectors = int(self.meta["n_detectors"])
        self.n_observables = int(self.meta["n_observables"])
        self.n_chunks = self._count_chunks()
        self.n = self.available if n is None else int(n)
        if self.n > self.available:
            raise ValueError(f"{self.dir}: {self.n} shots requested, {self.available} stored "
                             f"(ensure() grows the stream)")
        self._dets = None
        self._obs = None

    # ---- identity ---------------------------------------------------------
    @staticmethod
    def dir_for(inst: Instance, seed: int, runs_root: pathlib.Path = paths.RUNS) -> pathlib.Path:
        return pathlib.Path(runs_root) / inst.protocol / inst.name / "samples" / f"s{seed}"

    @property
    def available(self) -> int:
        """Shots stored in the stream."""
        return self.n_chunks * self.chunk_shots

    @property
    def shots(self) -> int:
        """Shots in this view (the first ``n`` of the stream)."""
        return self.n

    @property
    def key(self) -> str:
        return sample_key(self.seed, self.n)

    def chunk_path(self, k: int) -> pathlib.Path:
        return self.dir / f"chunk{k}.npz"

    def _count_chunks(self) -> int:
        k = 0
        while self.chunk_path(k).exists():
            k += 1
        return k

    def chunks(self) -> list[tuple[int, int, int]]:
        """(k, lo, hi) for every chunk this view touches: chunk k holds view rows [lo, hi)."""
        out = []
        for k in range(-(-self.n // self.chunk_shots)):
            lo = k * self.chunk_shots
            out.append((k, lo, min(lo + self.chunk_shots, self.n)))
        return out

    # ---- construction -----------------------------------------------------
    @classmethod
    def create(cls, inst: Instance, seed: int, chunk_shots: int,
               runs_root: pathlib.Path = paths.RUNS) -> "Samples":
        """A new, empty stream.  Refuses a seed that exists and a chunk size another
        stream of this cell already uses (their chunks would be the same shots)."""
        if int(chunk_shots) < 1:
            raise ValueError("chunk_shots must be at least 1")
        d = cls.dir_for(inst, seed, runs_root)
        if d.exists():
            raise FileExistsError(f"{d} exists (open it; ensure() grows it)")
        for other in d.parent.glob("s*/meta.json"):
            m = json.loads(other.read_text())
            if int(m["chunk_shots"]) == int(chunk_shots):
                raise FileExistsError(
                    f"{d.parent} already has stream s{m['seed']} with chunk size {chunk_shots}: "
                    f"grow that stream instead (streams of equal chunk size would share shots)")
        meta = {
            "instance": inst.label, "seed": int(seed), "chunk_shots": int(chunk_shots),
            "n_detectors": inst.n_detectors, "n_observables": inst.n_observables,
            "circuit_sha256": circuit_sha256(inst),
            "created": datetime.date.today().isoformat(),
        }
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        return cls(d, 0)

    @classmethod
    def open(cls, inst: Instance, seed: int, n: int | None = None,
             runs_root: pathlib.Path = paths.RUNS) -> "Samples":
        """The first ``n`` shots (default: all stored) of an existing stream."""
        s = cls(cls.dir_for(inst, seed, runs_root), n)
        s.check(inst)
        return s

    @classmethod
    def get(cls, inst: Instance, seed: int, shots: int,
            runs_root: pathlib.Path = paths.RUNS, chunk_shots: int | None = None) -> "Samples":
        """The first ``shots`` of stream ``seed``, growing it if needed; a missing stream
        is created with ``chunk_shots`` (default: ``shots``)."""
        d = cls.dir_for(inst, seed, runs_root)
        if d.exists():
            s = cls(d, 0)
            s.check(inst)
        else:
            s = cls.create(inst, seed, shots if chunk_shots is None else chunk_shots, runs_root)
        s.ensure(shots, inst)
        return cls(d, shots)

    def ensure(self, shots: int, inst: Instance) -> list[int]:
        """Grow the stream to at least ``shots`` in whole chunks (written to a temporary
        name, then renamed); returns the chunk indices drawn now."""
        self.check(inst)
        need = -(-int(shots) // self.chunk_shots)
        drawn = []
        for k in range(self.n_chunks, need):
            sampler = inst.circuit.compile_detector_sampler(seed=self.seed + k)
            dets, obs = sampler.sample(self.chunk_shots, separate_observables=True, bit_packed=True)
            tmp = self.dir / f"chunk{k}.tmp{os.getpid()}.npz"
            np.savez_compressed(tmp, dets=dets, obs=obs)
            os.replace(tmp, self.chunk_path(k))
            drawn.append(k)
        self.n_chunks = self._count_chunks()
        return drawn

    def check(self, inst: Instance) -> None:
        """The samples were drawn from this instance's current circuit."""
        if self.meta["instance"] != inst.label:
            raise ValueError(f"{self.dir} is from {self.meta['instance']}, not {inst.label}")
        if self.meta["circuit_sha256"] != circuit_sha256(inst):
            raise ValueError(f"{self.dir}: circuit changed since sampling; resample")

    # ---- access -----------------------------------------------------------
    def chunk_arrays(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(dets, obs) of chunk k alone, unpacked to bool."""
        with np.load(self.chunk_path(k)) as z:
            return _unpack(z["dets"], self.n_detectors), _unpack(z["obs"], self.n_observables)

    def _load_packed(self, name: str) -> np.ndarray:
        parts = []
        for k, lo, hi in self.chunks():
            with np.load(self.chunk_path(k)) as z:
                parts.append(z[name][:hi - lo])
        if not parts:
            width = -(-(self.n_detectors if name == "dets" else self.n_observables) // 8)
            return np.zeros((0, width), dtype=np.uint8)
        return np.concatenate(parts)

    @property
    def dets_packed(self) -> np.ndarray:
        """(n, ceil(n_det/8)) uint8: stim's b8 layout."""
        return self._load_packed("dets")

    @property
    def dets(self) -> np.ndarray:
        """(n, n_detectors) bool."""
        if self._dets is None:
            self._dets = _unpack(self.dets_packed, self.n_detectors)
        return self._dets

    @property
    def obs(self) -> np.ndarray:
        """(n, n_observables) bool."""
        if self._obs is None:
            self._obs = _unpack(self._load_packed("obs"), self.n_observables)
        return self._obs
