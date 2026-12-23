"""config.py - load and validate the PGE accelerator configuration.

The JSON describes the hardware only; everything circuit-dependent (counts,
degrees, partition, relabelling, width) is derived by the compiler and
reported in the manifest.  Sections:
  memory   banks, ports_per_bank
  engine   max_bits_per_step (faults per RREF transaction), max_clusters
  quant    fixed-point widths of the clustering weights (float mode: frac_bits null)
  cpsat    solver limits for the bank partition (CLI-overridable)
``banks`` must be a power of two (pi(c) = offset * B + bank, so bank is a
bit-slice of the index); gap_bits and vw_bits must be >= weight_bits.  The
circuit-dependent checks ``min_banks`` and ``resolve_max_clusters`` are
called by the later stages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# --------------------------------------------------------------------------- #
# quantisation (clustering weights; unused by the binary-gap v1 RREF)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class QuantSpec:
    """Fixed-point widths for the clustering weights (mirrors
    pge_jit.quantization_hardware.QuantConfig): resolution 2**-frac_bits nats
    over the stored weight, the vw / dp datapath and the gap accumulator.
    ``frac_bits = None`` selects float mode."""

    frac_bits: Optional[int] = None
    weight_bits: Optional[int] = None
    vw_bits: Optional[int] = None
    gap_bits: Optional[int] = None

    @property
    def quantized(self) -> bool:
        return self.frac_bits is not None

    @staticmethod
    def from_json(obj: Optional[dict]) -> "QuantSpec":
        if not obj:
            return QuantSpec()
        frac = obj.get("frac_bits")
        if frac is None:
            return QuantSpec()

        weight = obj.get("weight_bits")
        if weight is None:
            raise ValueError("quant.weight_bits is required when frac_bits is set")
        gap = obj.get("gap_bits", weight)
        vw = obj.get("vw_bits", gap)

        if frac < 0:
            raise ValueError(f"quant.frac_bits must be >= 0, got {frac}")
        if weight < 2:
            raise ValueError(f"quant.weight_bits must be >= 2, got {weight}")
        if gap < weight:
            raise ValueError(
                f"quant.gap_bits ({gap}) must be >= weight_bits ({weight})")
        if vw < weight:
            raise ValueError(
                f"quant.vw_bits ({vw}) must be >= weight_bits ({weight})")

        return QuantSpec(frac_bits=frac, weight_bits=weight,
                         vw_bits=vw, gap_bits=gap)

    def to_json(self) -> dict:
        if not self.quantized:
            return {"frac_bits": None}
        return {
            "frac_bits":   self.frac_bits,
            "weight_bits": self.weight_bits,
            "vw_bits":     self.vw_bits,
            "gap_bits":    self.gap_bits,
        }


# --------------------------------------------------------------------------- #
# CP-SAT knobs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CpSatSpec:
    """CP-SAT limits for the bank partition (balance objective: minimise the
    deepest bank)."""

    time_limit_s: float = 60.0
    num_workers: int = 8

    @staticmethod
    def from_json(obj: Optional[dict]) -> "CpSatSpec":
        obj = obj or {}
        spec = CpSatSpec(
            time_limit_s=float(obj.get("time_limit_s", 60.0)),
            num_workers=int(obj.get("num_workers", 8)),
        )
        if spec.time_limit_s <= 0:
            raise ValueError("cpsat.time_limit_s must be > 0")
        if spec.num_workers < 1:
            raise ValueError("cpsat.num_workers must be >= 1")
        return spec

    def to_json(self) -> dict:
        return {"time_limit_s": self.time_limit_s,
                "num_workers":  self.num_workers}


# --------------------------------------------------------------------------- #
# top-level config
# --------------------------------------------------------------------------- #
CONFIG_VERSION = 1


@dataclass(frozen=True)
class PGEConfig:
    name: str
    version: int
    banks: int                    # B, power of two
    ports_per_bank: int           # P, reads served per bank per cycle
    max_bits_per_step: int        # m, faults absorbed per RREF transaction
    max_clusters: Optional[int]   # C, None means "derive as ndet"
    quant: QuantSpec
    cpsat: CpSatSpec

    # ----------------------------------------------------------------- #
    # loading
    # ----------------------------------------------------------------- #
    @staticmethod
    def from_json_file(path) -> "PGEConfig":
        path = Path(path)
        with open(path) as f:
            data = json.load(f)
        return PGEConfig.from_dict(data, default_name=path.stem)

    @staticmethod
    def from_dict(data: dict, default_name: str = "pge") -> "PGEConfig":
        memory = data.get("memory", {})
        engine = data.get("engine", {})

        banks = memory.get("banks")
        if banks is None:
            raise ValueError("memory.banks is required")
        banks = int(banks)
        if banks < 1 or (banks & (banks - 1)) != 0:
            raise ValueError(
                f"memory.banks must be a power of two, got {banks}.  The "
                f"relabelling encodes pi(c) = offset*B + bank, so 'bank' is a "
                f"bit-slice of the index only when B is a power of two."
            )

        ports = int(memory.get("ports_per_bank", 1))
        if ports < 1:
            raise ValueError(f"memory.ports_per_bank must be >= 1, got {ports}")

        m = int(engine.get("max_bits_per_step", 4))
        if m < 1:
            raise ValueError(f"engine.max_bits_per_step must be >= 1, got {m}")

        max_clusters = engine.get("max_clusters")
        if max_clusters is not None:
            max_clusters = int(max_clusters)
            if max_clusters < 1:
                raise ValueError("engine.max_clusters must be >= 1")

        version = int(data.get("version", CONFIG_VERSION))
        if version != CONFIG_VERSION:
            raise ValueError(
                f"config version {version} is not supported "
                f"(this compiler reads version {CONFIG_VERSION})"
            )

        return PGEConfig(
            name=str(data.get("name", default_name)),
            version=version,
            banks=banks,
            ports_per_bank=ports,
            max_bits_per_step=m,
            max_clusters=max_clusters,
            quant=QuantSpec.from_json(data.get("quant")),
            cpsat=CpSatSpec.from_json(data.get("cpsat")),
        )

    # ----------------------------------------------------------------- #
    # circuit-dependent checks (called by the later stages, not at load)
    # ----------------------------------------------------------------- #
    def min_banks(self, max_fault_degree: int) -> int:
        """Feasible floor ceil(max_fault_degree / P): a fault's checks must
        land in distinct banks, at most P per bank."""
        if max_fault_degree <= 0:
            return 0
        return -(-max_fault_degree // self.ports_per_bank)   # ceil division

    def resolve_max_clusters(self, n_det: int) -> int:
        """Cluster slots to build.  ``None`` -> n_det (always enough: one seed
        per detector, slots never recycled); a smaller explicit value is not
        verified (measure with the runners' ``n_cluster_slots_used``); a value
        above n_det is rejected."""
        if self.max_clusters is None:
            return n_det
        if self.max_clusters > n_det:
            raise ValueError(
                f"engine.max_clusters ({self.max_clusters}) exceeds the "
                f"detector count ({n_det}); clusters are seeded at most one "
                f"per detector, so it can never be reached"
            )
        return self.max_clusters

    # ----------------------------------------------------------------- #
    def to_json(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "memory": {"banks":          self.banks,
                       "ports_per_bank": self.ports_per_bank},
            "engine": {"max_bits_per_step": self.max_bits_per_step,
                       "max_clusters":      self.max_clusters},
            "quant": self.quant.to_json(),
            "cpsat": self.cpsat.to_json(),
        }
