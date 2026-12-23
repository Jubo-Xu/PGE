"""Decoders behind one interface, and a runner that stores their output.

    Decoder.decode(dets) -> (predictions (shots, n_obs) bool, soft (shots,) float | None)

Adapters: pymatching (default DEM "matchable" when present), pymatching_gap
(complementary gap, soft = |w_on - w_off| nats, one observable), bposd, tesseract
(soft = cost, not a gap), bplsd_cluster (cluster norm fraction, lower better),
chromobius.

Run layout (lib/chunked.py), run_name = <decoder>__dem<dem>__mask<mask>[__all][__<tag>]__s<seed>:
    config.json    decoder, dem, mask, params, soft flags, stream
    chunk<k>.npz   predictions, error (= predictions ^ truth) (shots, n_obs) bool;
                   reject (the mask per shot), decoded (shots,) bool; soft (shots,) f32
                   when the decoder has one; meta adds n_rejected, n_decoded
Only shots the mask keeps are decoded unless decode_all (the decoder never sees the
mask); undecoded shots have predictions 0 and soft NaN.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import pathlib
import sys

import numpy as np
import stim

from . import paths
from .chunked import ChunkedRun
from .instance import Instance
from .samples import Samples


class Decoder:
    name: str = ""
    default_dem = "raw"
    soft_name: str | None = None
    soft_is_gap: bool = False      # True only when soft may be thresholded as a gap
    soft_higher_is_better: bool = True   # orientation of that gap

    def __init__(self, inst: Instance, dem_name: str | None = None, **params):
        self.inst = inst
        self.dem_name = dem_name or self.default_dem_for(inst)
        unknown = set(params) - set(self.defaults())
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; "
                             f"known {sorted(self.defaults())}")
        self.params = {**self.defaults(), **params}
        self.dem = inst.dem(self.dem_name)
        self.n_obs = self.dem.num_observables
        self.build()

    @classmethod
    def default_dem_for(cls, inst: Instance) -> str:
        return cls.default_dem if cls.default_dem in inst.dem_names else "raw"

    @staticmethod
    def defaults() -> dict:
        return {}

    def tag(self) -> str:
        """Non-default params, for the run name."""
        d = self.defaults()
        return "_".join(f"{k}{v}" for k, v in sorted(self.params.items()) if v != d[k])

    def build(self) -> None:
        pass

    def prepare(self, dets: np.ndarray) -> np.ndarray:
        """Pad for a derived DEM's extra detectors."""
        ps = self.inst.postselect
        return ps.pad_detectors(dets, self.dem_name) if self.dem_name in ps.dems else dets

    def decode(self, dets: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError


class PyMatching(Decoder):
    name = "pymatching"
    default_dem = "matchable"

    def build(self):
        import pymatching
        self.m = pymatching.Matching.from_detector_error_model(self.dem)

    def decode(self, dets):
        return self.m.decode_batch(self.prepare(dets)).astype(bool), None


def dem_with_obs_detector(dem: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """Append one detector that every observable-flipping error also flips (upstream
    cultivation's ``_dem_with_obs_detector`` construction)."""
    obs_det = stim.target_relative_detector_id(dem.num_detectors)
    out = stim.DetectorErrorModel()
    out.append("detector", [-10, -10, -10, -10, -10], [obs_det])
    for inst in dem:
        if inst.type == "error":
            targets = []
            for t in inst.targets_copy():
                if t.is_logical_observable_id():
                    targets.append(obs_det)
                targets.append(t)
            out.append("error", inst.args_copy(), targets)
        else:
            out.append(inst)
    return out


class PyMatchingGap(PyMatching):
    name = "pymatching_gap"
    soft_name = "complementary_gap"
    soft_is_gap = True

    def build(self):
        import pymatching
        if self.n_obs != 1:
            raise ValueError("pymatching_gap needs exactly one observable")
        self.m = pymatching.Matching.from_detector_error_model(dem_with_obs_detector(self.dem))

    def decode(self, dets):
        d = self.prepare(dets).astype(bool)
        col = np.zeros((len(d), 1), dtype=bool)
        _, w_off = self.m.decode_batch(np.concatenate([d, col], axis=1), return_weights=True)
        _, w_on = self.m.decode_batch(np.concatenate([d, ~col], axis=1), return_weights=True)
        pred = (w_on < w_off)[:, None]
        return pred, np.abs(w_on - w_off).astype(np.float32)


class BPOSD(Decoder):
    name = "bposd"

    @staticmethod
    def defaults():
        return dict(max_iter=20, bp_method="minimum_sum", ms_scaling_factor=0.625,
                    schedule="parallel", osd_method="OSD_0", osd_order=0)

    def build(self):
        from ldpc.bposd_decoder import BpOsdDecoder
        from ldpc.ckt_noise.dem_matrices import detector_error_model_to_check_matrices
        m = detector_error_model_to_check_matrices(self.dem, allow_undecomposed_hyperedges=True)
        self.dec = BpOsdDecoder(m.check_matrix, error_channel=list(m.priors), **self.params)
        self.obs_matrix = m.observables_matrix

    def decode(self, dets):
        d = self.prepare(dets).astype(np.uint8)
        pred = np.zeros((len(d), self.n_obs), dtype=bool)
        for i, syn in enumerate(d):
            if syn.any():
                pred[i] = (self.obs_matrix @ self.dec.decode(syn)) % 2
        return pred, None


class Tesseract(Decoder):
    name = "tesseract"
    soft_name = "mle_cost"

    @staticmethod
    def defaults():
        return dict(det_beam=20, beam_climbing=False, pqlimit=200_000,
                    sparsify_errors=False, sparsify_base_degree=3)

    def build(self):
        from tesseract_decoder import tesseract as t
        self.dec = t.TesseractDecoder(t.TesseractConfig(dem=self.dem, **self.params))

    def decode(self, dets):
        d = self.prepare(dets).astype(bool)
        pred = np.zeros((len(d), self.n_obs), dtype=bool)
        cost = np.zeros(len(d), dtype=np.float32)
        for i, syn in enumerate(d):
            errs = self.dec.decode_to_errors(syn)
            pred[i] = self.dec.get_observables_from_errors(errs)
            cost[i] = self.dec.cost_from_errors(errs)
        return pred, cost


class BPLSDCluster(Decoder):
    """BP+LSD with the cluster confidence metric of arXiv:2510.05795
    (postselectors/ldpc_post_selection); soft = cluster norm fraction Q in [0, 1],
    lower = more confident.  Defaults are the paper's settings."""
    name = "bplsd_cluster"
    soft_name = "cluster_norm_fraction"
    soft_is_gap = True
    soft_higher_is_better = False

    @staticmethod
    def defaults():
        return dict(method="llr", alpha=2.0, max_iter=30, bp_method="minimum_sum",
                    ms_scaling_factor=1.0, lsd_method="LSD_0", lsd_order=0)

    def build(self):
        src = paths.POSTSELECTORS / "ldpc_post_selection" / "upstream" / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from ldpc_post_selection import SoftOutputsBpLsdDecoder
        from ldpc_post_selection.stim_tools import dem_to_parity_check
        from ldpc_post_selection.cluster_tools import compute_cluster_norm_fraction
        if self.params["method"] not in ("size", "llr"):
            raise ValueError("bplsd_cluster: method must be 'size' or 'llr'")
        # the package's own DEM conversion: the Tanner graph of the paper's numbers
        H, obs, p = dem_to_parity_check(self.dem, merge_duplicates=True)
        kw = {k: v for k, v in self.params.items() if k not in ("method", "alpha")}
        self.dec = SoftOutputsBpLsdDecoder(H=H, p=p, obs_matrix=obs, **kw)
        self.obs_matrix = obs.toarray().astype(np.int64)      # int: parity, not OR
        self._norm_fraction = compute_cluster_norm_fraction
        self._key = "cluster_sizes" if self.params["method"] == "size" else "cluster_llrs"

    def decode(self, dets):
        d = self.prepare(dets).astype(np.uint8)
        pred = np.zeros((len(d), self.n_obs), dtype=bool)
        soft = np.zeros(len(d), dtype=np.float32)              # no detection event: Q = 0
        for i, syn in enumerate(d):
            if syn.any():
                fault_pattern, _, _, out = self.dec.decode(syn)
                fault_pattern = np.asarray(fault_pattern).astype(np.int64)
                pred[i] = (self.obs_matrix @ fault_pattern) % 2
                soft[i] = self._norm_fraction(out[self._key], self.params["alpha"])
        return pred, soft


class Chromobius(Decoder):
    """Chromobius colour-code decoder (arXiv:2312.08813); needs the basis/colour code at
    detector coordinate index 3.  Verdict only."""
    name = "chromobius"

    def build(self):
        import chromobius
        self.dec = chromobius.compile_decoder_for_dem(self.dem)

    def decode(self, dets):
        packed = np.packbits(self.prepare(dets).astype(bool), axis=1, bitorder="little")
        pred = self.dec.predict_obs_flips_from_dets_bit_packed(packed)
        return (np.unpackbits(pred, axis=1, bitorder="little")[:, :self.n_obs].astype(bool),
                None)


DECODERS = {c.name: c for c in (PyMatching, PyMatchingGap, BPOSD, Tesseract, BPLSDCluster,
                                Chromobius)}


def make_decoder(name: str, inst: Instance, dem_name: str | None = None, **params) -> Decoder:
    if name not in DECODERS:
        raise KeyError(f"unknown decoder {name!r}; available {sorted(DECODERS)}")
    return DECODERS[name](inst, dem_name, **params)


# ---- runner -----------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class DecodeConfig:
    decoder: str = "pymatching"
    dem_name: str | None = None        # None = the decoder's default for the instance
    mask: str | None = None            # None = the DEM's default_mask, else "none"
    decode_all: bool = False
    params: tuple[tuple[str, object], ...] = ()

    def resolve(self, inst: Instance) -> tuple[str, str]:
        """(dem_name, mask_name) for this instance, both validated."""
        if self.decoder not in DECODERS:
            raise KeyError(f"unknown decoder {self.decoder!r}; available {sorted(DECODERS)}")
        dem = self.dem_name or DECODERS[self.decoder].default_dem_for(inst)
        if dem not in inst.dem_names:
            raise KeyError(f"{inst.label}: no DEM {dem!r}; available {inst.dem_names}")
        mask = self.mask
        if mask is None:
            mask = inst.meta["dems"][dem].get("default_mask", "none")
        inst.postselect.mask(mask)                      # validates the name
        if dem in inst.postselect.dems:
            inst.postselect.dem_path(dem, mask)         # validates requires_mask
            if self.decode_all and inst.postselect.dems[dem].get("requires_mask"):
                raise ValueError(f"decode_all is not possible on DEM {dem!r}: it is only "
                                 f"valid for shots kept by its required mask")
        return dem, mask

    def tag(self) -> str:
        """Non-default params (== Decoder.tag()) without building a decoder."""
        d = DECODERS[self.decoder].defaults()
        params = dict(self.params)
        unknown = set(params) - set(d)
        if unknown:
            raise ValueError(f"{self.decoder}: unknown params {sorted(unknown)}; "
                             f"known {sorted(d)}")
        return "_".join(f"{k}{v}" for k, v in sorted(params.items()) if v != d[k])

    def run_name(self, inst: Instance, stream: str, tag: str | None = None) -> str:
        """``stream`` is ``s<seed>`` (the sample stream the run is on)."""
        dem, mask = self.resolve(inst)
        parts = [self.decoder, f"dem{dem}", f"mask{mask}"]
        if self.decode_all:
            parts.append("all")
        tag = self.tag() if tag is None else tag
        if tag:
            parts.append(tag)
        parts.append(stream)
        return "__".join(parts)


_W: dict = {}


def _worker_init(inst_dir: str, cfg: DecodeConfig) -> None:
    inst = Instance.load(inst_dir)
    dem, _ = cfg.resolve(inst)
    _W["dec"] = make_decoder(cfg.decoder, inst, dem, **dict(cfg.params))


def _decode_chunk(dets: np.ndarray):
    return _W["dec"].decode(dets)


class DecodeRun(ChunkedRun):
    """A decoder run on a stream, viewed as its first ``n`` shots (default: all stored)."""

    predictions = property(lambda s: s.arrays["predictions"])
    error = property(lambda s: s.arrays["error"])
    reject = property(lambda s: s.arrays["reject"])
    decoded = property(lambda s: s.arrays["decoded"])
    soft = property(lambda s: s.arrays.get("soft"))

    @staticmethod
    def path_for(inst: Instance, seed: int, cfg: DecodeConfig,
                 runs_root: pathlib.Path = paths.RUNS) -> pathlib.Path:
        return (pathlib.Path(runs_root) / inst.protocol / inst.name / "decode"
                / cfg.run_name(inst, f"s{seed}"))

    @classmethod
    def ensure(cls, inst: Instance, samples: Samples, cfg: DecodeConfig,
               runs_root: pathlib.Path = paths.RUNS, workers: int = 1,
               chunk: int = 256, force: bool = False) -> "DecodeRun":
        """The run over the sample view; missing chunks computed (``force`` recomputes all)."""
        samples.check(inst)
        dem, mask = cfg.resolve(inst)
        dec = make_decoder(cfg.decoder, inst, dem, **dict(cfg.params))   # validates params
        out = cls.path_for(inst, samples.seed, cfg, runs_root)
        assert out.name == cfg.run_name(inst, f"s{samples.seed}", dec.tag())
        config = {
            "instance": inst.label, "sample": f"s{samples.seed}",
            "decoder": cfg.decoder, "dem": dem, "dem_n_detectors": dec.dem.num_detectors,
            "mask": mask, "decode_all": cfg.decode_all,
            "params": dec.params, "soft_name": dec.soft_name, "soft_is_gap": dec.soft_is_gap,
            "soft_higher_is_better": dec.soft_higher_is_better, "run_name": out.name,
            "n_observables": inst.n_observables,
        }

        def compute(view, workers, chunk):
            dets, obs = view.dets, view.obs
            reject = inst.postselect.reject_flags(dets, mask)
            decoded = np.ones(len(dets), dtype=bool) if cfg.decode_all else ~reject
            idx = np.flatnonzero(decoded)
            parts = [dets[idx[i:i + chunk]] for i in range(0, len(idx), chunk)]
            if workers <= 1:
                _W["dec"] = dec
                res = [_decode_chunk(c) for c in parts]
            else:
                with multiprocessing.Pool(workers, initializer=_worker_init,
                                          initargs=(str(inst.dir), cfg)) as pool:
                    res = pool.map(_decode_chunk, parts)
            pred = np.zeros((len(dets), inst.n_observables), dtype=bool)
            arrays = {"predictions": pred, "reject": reject, "decoded": decoded}
            if res:
                pred[idx] = np.concatenate([p for p, _ in res])
                if dec.soft_name is not None:
                    soft = np.full(len(dets), np.nan, dtype=np.float32)
                    soft[idx] = np.concatenate([s for _, s in res])
                    arrays["soft"] = soft
            arrays["error"] = pred ^ obs
            return arrays, {"n_rejected": int(reject.sum()), "n_decoded": int(decoded.sum())}

        return super().ensure(out, samples, config, compute, workers, chunk, force)
