"""Per-shot results of one configuration over one sample stream, stored chunk by
chunk in step with the stream (``lib/samples.py``):

    runs/<protocol>/<name>/<kind>/<config>__s<seed>/
        config.json    the configuration (with seed, chunk_shots, the stream's meta)
        chunk<k>.npz   per-shot arrays for sample chunk k + ``meta`` json (shots,
                       seconds, workers, created, subclass extras)

``ensure`` computes only the view's chunks not stored yet (``force`` recomputes them)
and refuses a folder whose config.json differs.  Loading cuts the concatenated chunks
at n.  Subclasses supply ``compute(view, workers, chunk) -> (arrays, extra_meta)``.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import time
from collections.abc import Mapping

import numpy as np

from .samples import Samples


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class _ChunkView:
    """The shots of one chunk of a stream, with the access API runs use."""

    def __init__(self, samples: Samples, k: int):
        self.k = k
        self.shots = samples.chunk_shots
        self.dets, self.obs = samples.chunk_arrays(k)


class _Columns(Mapping):
    """The per-shot arrays of a view, loaded by name on first access and cut at n."""

    def __init__(self, run: "ChunkedRun"):
        self._run = run
        self._cache: dict[str, np.ndarray] = {}
        if run.n_chunks:
            with np.load(run.chunk_path(0)) as z:
                self._names = [f for f in z.files if f != "meta"]
        else:
            self._names = []

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._names:
            raise KeyError(name)
        if name not in self._cache:
            parts = []
            for k, lo, hi in self._run.chunks():
                with np.load(self._run.chunk_path(k)) as z:
                    parts.append(z[name][:hi - lo])
            self._cache[name] = np.concatenate(parts) if parts else np.zeros(0)
        return self._cache[name]

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


class ChunkedRun:
    CONFIG_IGNORE = ("created",)          # not compared with the stored config

    def __init__(self, dir: pathlib.Path, n: int | None = None):
        self.dir = pathlib.Path(dir)
        self.config = json.loads((self.dir / "config.json").read_text())
        self.chunk_shots = int(self.config["chunk_shots"])
        self.n_chunks = self._count_chunks()
        self.n = self.available if n is None else int(n)
        if self.n > self.available:
            raise ValueError(f"{self.dir}: {self.n} shots requested, {self.available} stored")
        self.computed: list[int] = []     # chunks computed by the ensure() that made this object
        self._arrays: _Columns | None = None

    # ---- layout -----------------------------------------------------------
    def chunk_path(self, k: int) -> pathlib.Path:
        return self.dir / f"chunk{k}.npz"

    def _count_chunks(self) -> int:
        k = 0
        while self.chunk_path(k).exists():
            k += 1
        return k

    @property
    def available(self) -> int:
        return self.n_chunks * self.chunk_shots

    @property
    def shots(self) -> int:
        return self.n

    @property
    def seed(self) -> int:
        return int(self.config["seed"])

    def chunks(self) -> list[tuple[int, int, int]]:
        out = []
        for k in range(-(-self.n // self.chunk_shots)):
            lo = k * self.chunk_shots
            out.append((k, lo, min(lo + self.chunk_shots, self.n)))
        return out

    def chunk_meta(self, k: int) -> dict:
        with np.load(self.chunk_path(k)) as z:
            return json.loads(str(z["meta"]))

    def on(self, samples: Samples) -> bool:
        """This view is the same shots as the sample view."""
        return self.seed == samples.seed and self.chunk_shots == samples.chunk_shots \
            and self.n == samples.n

    # ---- arrays -----------------------------------------------------------
    @property
    def arrays(self) -> Mapping[str, np.ndarray]:
        """Per-shot arrays of the view, each loaded on first access."""
        if self._arrays is None:
            self._arrays = _Columns(self)
        return self._arrays

    @property
    def seconds(self) -> float:
        """Compute time of the view's chunks (whole chunks)."""
        return float(sum(self.chunk_meta(k)["seconds"] for k, _, _ in self.chunks()))

    # ---- construction -----------------------------------------------------
    @staticmethod
    def missing_chunks(out: pathlib.Path, samples: Samples) -> list[int]:
        """Chunks of the sample view that ``out`` does not hold yet."""
        out = pathlib.Path(out)
        return [k for k, _, _ in samples.chunks() if not (out / f"chunk{k}.npz").exists()]

    @classmethod
    def ensure(cls, out: pathlib.Path, samples: Samples, config: dict, compute,
               workers: int = 1, chunk: int = 256, force: bool = False):
        out = pathlib.Path(out)
        config = dict(config, seed=samples.seed, chunk_shots=samples.chunk_shots,
                      sample_meta=samples.meta)
        config = json.loads(json.dumps(config))        # as stored (tuples become lists)
        cfg_path = out / "config.json"
        if cfg_path.exists():
            stored = json.loads(cfg_path.read_text())
            a = {k: v for k, v in stored.items() if k not in cls.CONFIG_IGNORE}
            b = {k: v for k, v in config.items() if k not in cls.CONFIG_IGNORE}
            if a != b:
                diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                raise ValueError(f"{out}: stored config differs in {diff}; "
                                 f"this folder belongs to another configuration")
        else:
            out.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(dict(config, created=_now()), indent=1) + "\n")
        todo = [k for k, _, _ in samples.chunks()] if force else cls.missing_chunks(out, samples)
        for k in todo:
            t0 = time.perf_counter()
            arrays, extra = compute(_ChunkView(samples, k), workers, chunk)
            meta = dict(shots=samples.chunk_shots, seconds=time.perf_counter() - t0,
                        workers=workers, created=_now(), **extra)
            tmp = out / f"chunk{k}.tmp{os.getpid()}.npz"
            np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
            os.replace(tmp, out / f"chunk{k}.npz")
        run = cls(out, samples.shots)
        run.computed = todo
        return run
