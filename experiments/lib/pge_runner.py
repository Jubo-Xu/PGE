"""Run one PGE configuration over a sample stream and store every shot's whole gap
trajectory; thresholds and masks are applied at analysis time.

    runs/<protocol>/<name>/pge/<run_name>/
        config.json    everything that produced the result
        chunk<k>.npz   gap_trajectory (shots, rounds) f32 (inf = no gap);
                       gap_per_obs_trajectory (shots, rounds, n_obs) when the gap type
                       has one; one column per scalar per-shot stat; meta adds rounds, columns
    run_name = <backend>__<gap_type>_<aggregate>[_norm]__ogs<k>_bps<m>__<q<f>.<w>.<g>|float>
               [__ones][__dem<name>]__s<seed>

Backends: the pge_jit models ``python_sync_hardware`` (per-cluster) and
``python_sync_global_hardware`` (global RREF, binary only) in a process pool; ``cpp``
= the C++ core (``import pge``) in one process with OpenMP threads, same columns
(``CPP_COLUMNS``), fixed point bit-identical, binary gap by the hardware rule.
"""

from __future__ import annotations

import dataclasses
import importlib
import multiprocessing
import pathlib

import numpy as np

from . import paths
from .chunked import ChunkedRun
from .instance import Instance
from .samples import Samples

BACKENDS = ("python_sync_hardware", "python_sync_global_hardware", "cpp")
HW_QUANT = (4, 16, 16)   # frac_bits, weight_bits, gap_bits of config_b16_m4_q16

# The C++ core's gap types / per-observable forms (pge.PGE).
CPP_GAP_TYPES = ("binary", "prior_weight", "fault_prior_weight", "fault_virtual_weight",
                 "num_check", "num_fault")
CPP_PER_OBS_GAP_TYPES = ("binary", "prior_weight")
# stored column -> ("result" attribute | "stats" key) of a pge.BatchResult
CPP_COLUMNS = {
    "n_total_logical_errors": ("result", "n_null_logical"),
    "n_total_clusters": ("stats", "n_clusters"),
    "n_grow_one_step": ("stats", "n_steps"),
    "n_active_valid_clusters": ("stats", "n_valid_clusters"),
    "max_cluster_fault_nodes": ("stats", "max_cluster_faults"),
    "max_cluster_check_nodes": ("stats", "max_cluster_dets"),
    "max_total_rref_rows": ("stats", "max_total_rows"),
    "max_growing": ("stats", "max_growing"),
    "first_round_logical_error_anywhere": ("stats", "first_round_le"),
}
CPP_SLICE = 250_000     # shots per decode_batch call (bounds the f64 trajectories in memory)


def _backend(name: str):
    return importlib.import_module(f"pge_jit.backends.{name}")


def _pge():
    try:
        import pge
    except ImportError as e:
        raise ImportError("the cpp backend needs the C++ core: pip install -e algorithms/ "
                          "--no-build-isolation") from e
    return pge


@dataclasses.dataclass(frozen=True)
class PGEConfig:
    backend: str = "python_sync_hardware"
    gap_type: str = "prior_weight"
    aggregate: str = "min"
    normalize: bool = False
    over_grow_step: int = 5
    bits_per_step: int = 4
    quant: tuple[int, int, int] | None = HW_QUANT    # None = float mode
    ones: bool = False                                # growth weights all 1
    dem_name: str = "raw"

    def run_name(self, stream: str) -> str:
        """``stream`` is ``s<seed>`` (the sample stream the run is on)."""
        q = "float" if self.quant is None else "q{}.{}.{}".format(*self.quant)
        parts = [self.backend,
                 f"{self.gap_type}_{self.aggregate}" + ("_norm" if self.normalize else ""),
                 f"ogs{self.over_grow_step}_bps{self.bits_per_step}", q]
        if self.ones:
            parts.append("ones")
        if self.dem_name != "raw":
            parts.append(f"dem{self.dem_name}")
        parts.append(stream)
        return "__".join(parts)

    def check(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {self.backend!r}")
        if self.backend == "cpp":
            _pge()
            supported = CPP_GAP_TYPES
        else:
            supported = _backend(self.backend).SUPPORTED_GAP_TYPES
        if self.gap_type not in supported:
            raise ValueError(f"{self.backend} supports gap types {supported}, "
                             f"not {self.gap_type!r}")

    @property
    def per_obs(self) -> bool:
        if self.backend == "cpp":
            return self.gap_type in CPP_PER_OBS_GAP_TYPES
        return self.gap_type in _backend(self.backend).SUPPORTED_PER_OBS_GAP_TYPES

    def estimator(self, dem_text: str):
        """The C++ estimator of this configuration (cpp backend)."""
        pge = _pge()
        return pge.PGE(dem_text, over_grow_step=self.over_grow_step, bits_per_step=self.bits_per_step,
                       gap_type=self.gap_type, aggregate=self.aggregate, normalize=self.normalize,
                       quant=None if self.quant is None else tuple(self.quant),
                       cluster_weights="ones" if self.ones else "real")


# ---- worker side ------------------------------------------------------
_W: dict = {}


def _worker_init(dem_text: str, cfg: PGEConfig) -> None:
    import stim
    from parity_matrix_construct_jit import ParityCheckMatricesJIT
    from quantization_hardware import QuantConfig
    mod = _backend(cfg.backend)
    pcm = ParityCheckMatricesJIT.from_DEM(stim.DetectorErrorModel(dem_text))
    quant = None if cfg.quant is None else QuantConfig.fixed(*cfg.quant)
    cl = mod.build_clustering(pcm, quant=quant)
    if cfg.ones:
        cl.configure_clustering_weights("ones")
    _W.update(mod=mod, cl=cl, cfg=cfg)


def _run_chunk(dets: np.ndarray) -> list[dict]:
    cfg = _W["cfg"]
    stats = _W["mod"].run_batch(
        _W["cl"], dets.astype(np.uint8),
        over_grow_step=cfg.over_grow_step, bits_per_step=cfg.bits_per_step,
        gap_type=cfg.gap_type, aggregate=cfg.aggregate, normalize=cfg.normalize,
        collect_stats=True)
    for s in stats:
        s.pop("per_cluster_first_round_logical_error", None)
    return stats


# ---- driver side ------------------------------------------------------
_NOT_COLUMNS = {"gap_trajectory", "gap_per_obs_trajectory", "final_gap",
                "final_gap_per_obs", "gap_type", "aggregate", "normalize", "asb"}


def _columns(stats: list[dict], per_obs: bool) -> dict[str, np.ndarray]:
    """Per-shot stats dicts -> arrays: trajectories f32, scalars one column each
    (int64, or f32 with NaN for None); everything else dropped."""
    out = {"gap_trajectory": np.array([s["gap_trajectory"] for s in stats], dtype=np.float32)}
    if per_obs:
        out["gap_per_obs_trajectory"] = np.array(
            [s["gap_per_obs_trajectory"] for s in stats], dtype=np.float32)
    keys = sorted({k for s in stats for k in s} - _NOT_COLUMNS)
    for k in keys:
        vals = [s.get(k) for s in stats]
        if any(isinstance(v, (bool, str)) or
               not isinstance(v, (int, float, type(None))) for v in vals):
            continue
        if all(v is None for v in vals):
            continue
        if any(v is None for v in vals) or any(isinstance(v, float) for v in vals):
            out[k] = np.array([np.nan if v is None else v for v in vals], dtype=np.float32)
        else:
            out[k] = np.array(vals, dtype=np.int64)
    return out


def _columns_cpp(res, per_obs: bool) -> dict[str, np.ndarray]:
    """A pge.BatchResult (trajectory + stats) -> the stored columns."""
    out = {"gap_trajectory": np.asarray(res.trajectory, dtype=np.float32)}
    if per_obs:
        out["gap_per_obs_trajectory"] = np.asarray(res.trajectory_per_obs, dtype=np.float32)
    for col, (where, name) in CPP_COLUMNS.items():
        v = np.asarray(getattr(res, name) if where == "result" else res.stats[name])
        if col == "first_round_logical_error_anywhere":
            out[col] = np.where(v < 0, np.nan, v).astype(np.float32)
        else:
            out[col] = v.astype(np.int64)
    return out


def _run_cpp(est, dets: np.ndarray, per_obs: bool, threads: int) -> dict[str, np.ndarray]:
    """decode_batch over slices of CPP_SLICE shots, columns concatenated."""
    parts = []
    for i in range(0, len(dets), CPP_SLICE):
        res = est.decode_batch(dets[i:i + CPP_SLICE], trajectory=True, per_obs=per_obs,
                               stats=True, threads=threads)
        if res.stuck.any():
            raise RuntimeError(f"{int(res.stuck.sum())} shots are inconsistent with the model (stuck)")
        parts.append(_columns_cpp(res, per_obs))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


class PGERun(ChunkedRun):
    """A PGE run on a stream, viewed as its first ``n`` shots (default: all stored)."""

    @property
    def gap_trajectory(self) -> np.ndarray:            # (shots, rounds)
        return self.arrays["gap_trajectory"]

    @property
    def final_gap(self) -> np.ndarray:                 # (shots,)
        return self.gap_trajectory[:, -1]

    @property
    def gap_per_obs_trajectory(self) -> np.ndarray | None:   # (shots, rounds, n_obs)
        return self.arrays.get("gap_per_obs_trajectory")

    @property
    def rounds(self) -> int:
        return int(self.chunk_meta(0)["rounds"])

    @staticmethod
    def path_for(inst: Instance, seed: int, cfg: PGEConfig,
                 runs_root: pathlib.Path = paths.RUNS) -> pathlib.Path:
        return (pathlib.Path(runs_root) / inst.protocol / inst.name / "pge"
                / cfg.run_name(f"s{seed}"))

    @classmethod
    def ensure(cls, inst: Instance, samples: Samples, cfg: PGEConfig,
               runs_root: pathlib.Path = paths.RUNS, workers: int = 1,
               chunk: int = 256, force: bool = False) -> "PGERun":
        """The run over the sample view; missing chunks computed (``force`` recomputes all)."""
        cfg.check()
        samples.check(inst)
        dem_text = str(inst.dem(cfg.dem_name))
        out = cls.path_for(inst, samples.seed, cfg, runs_root)
        config = {
            "instance": inst.label, "sample": f"s{samples.seed}", "dem": cfg.dem_name,
            "dem_n_detectors": inst.meta["dems"][cfg.dem_name]["n_detectors"],
            "pge": dataclasses.asdict(cfg), "run_name": out.name,
            "n_observables": inst.n_observables, "per_obs": cfg.per_obs,
        }

        est = cfg.estimator(dem_text) if cfg.backend == "cpp" else None

        def compute(view, workers, chunk):
            dets = view.dets
            if est is not None:
                arrays = _run_cpp(est, dets, cfg.per_obs, max(workers, 1))
                return arrays, {"rounds": int(arrays["gap_trajectory"].shape[1]),
                                "columns": sorted(arrays)}
            parts = [dets[i:i + chunk] for i in range(0, len(dets), chunk)]
            if workers <= 1:
                _worker_init(dem_text, cfg)
                stats = [s for c in parts for s in _run_chunk(c)]
            else:
                with multiprocessing.Pool(workers, initializer=_worker_init,
                                          initargs=(dem_text, cfg)) as pool:
                    stats = [s for r in pool.map(_run_chunk, parts) for s in r]
            arrays = _columns(stats, cfg.per_obs)
            return arrays, {"rounds": int(arrays["gap_trajectory"].shape[1]),
                            "columns": sorted(arrays)}

        return super().ensure(out, samples, config, compute, workers, chunk, force)
