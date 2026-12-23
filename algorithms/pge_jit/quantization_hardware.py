"""
quantization_hardware.py - fixed-point number system of the PGE hardware model.

QuantConfig: float mode (plain floats, float('inf')) or fixed mode, unsigned
words with resolution delta = 2**-frac_bits nats in three widths: weight_bits
(stored fault weight, pivot_weight), vw_bits (dp / candidate datapath,
defaults to gap_bits), gap_bits (gap sums, min_gap).  The all-ones word of
each domain is the +inf sentinel (absorbing, initial value, image of
p outside (0,1)); finite + finite saturates to all-ones - 1.  Weight
quantization: +inf -> sentinel, w < 0 -> 0, else round(w / delta) clamped to
weight_inf - 1 (Python round = half to even).  Saturating adds are
associative, so fold order never changes a fixed-mode result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

Number = Union[int, float]


@dataclass(frozen=True)
class QuantConfig:
    """Number-system configuration; build with float64() or fixed().

    frac_bits None = float mode (all other fields None).  Invariants:
    gap_bits >= weight_bits and vw_bits >= weight_bits.
    """

    frac_bits: Optional[int] = None
    weight_bits: Optional[int] = None
    vw_bits: Optional[int] = None
    gap_bits: Optional[int] = None

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @staticmethod
    def float64() -> "QuantConfig":
        """No quantization: floats, plain adds, float('inf')."""
        return QuantConfig(frac_bits=None)

    @staticmethod
    def fixed(frac_bits: int,
              weight_bits: int,
              gap_bits: Optional[int] = None,
              vw_bits: Optional[int] = None) -> "QuantConfig":
        """Fixed-point mode: frac_bits >= 0, weight_bits >= 2; gap_bits
        defaults to weight_bits, vw_bits to gap_bits, both >= weight_bits."""
        if frac_bits < 0:
            raise ValueError(f"frac_bits must be >= 0, got {frac_bits}")
        if weight_bits < 2:
            raise ValueError(f"weight_bits must be >= 2, got {weight_bits}")
        if gap_bits is None:
            gap_bits = weight_bits
        if vw_bits is None:
            vw_bits = gap_bits
        if gap_bits < weight_bits:
            raise ValueError(
                f"gap_bits ({gap_bits}) must be >= weight_bits ({weight_bits})"
            )
        if vw_bits < weight_bits:
            raise ValueError(
                f"vw_bits ({vw_bits}) must be >= weight_bits ({weight_bits})"
            )
        return QuantConfig(frac_bits=frac_bits,
                           weight_bits=weight_bits,
                           vw_bits=vw_bits,
                           gap_bits=gap_bits)

    # ------------------------------------------------------------------
    # Mode / constants
    # ------------------------------------------------------------------
    @property
    def quantized(self) -> bool:
        return self.frac_bits is not None

    @property
    def delta(self) -> float:
        """Value of one LSB in nats (1.0 in float mode for convenience)."""
        return 2.0 ** -self.frac_bits if self.quantized else 1.0

    @property
    def weight_inf(self) -> Number:
        """+inf sentinel of the weight domain (all-ones word)."""
        return (1 << self.weight_bits) - 1 if self.quantized else float('inf')

    @property
    def vw_inf(self) -> Number:
        """+inf sentinel of the vw domain (all-ones word)."""
        return (1 << self.vw_bits) - 1 if self.quantized else float('inf')

    @property
    def gap_inf(self) -> Number:
        """+inf sentinel of the gap domain (all-ones word)."""
        return (1 << self.gap_bits) - 1 if self.quantized else float('inf')

    @property
    def weight_max_finite(self) -> Number:
        """Largest finite weight word (= weight_inf - 1)."""
        return (1 << self.weight_bits) - 2 if self.quantized else float('inf')

    @property
    def vw_max_finite(self) -> Number:
        """Largest finite vw word (saturation target)."""
        return (1 << self.vw_bits) - 2 if self.quantized else float('inf')

    @property
    def gap_max_finite(self) -> Number:
        """Largest finite gap word (saturation target)."""
        return (1 << self.gap_bits) - 2 if self.quantized else float('inf')

    @property
    def zero_weight(self) -> Number:
        return 0 if self.quantized else 0.0

    # ------------------------------------------------------------------
    # Weight quantization (offline: codebook / LUT construction)
    # ------------------------------------------------------------------
    def quantize_weight(self, w: float) -> Number:
        """Quantize one float weight (nats) into the weight domain (module rules)."""
        if not self.quantized:
            return float(w)
        if math.isnan(w):
            raise ValueError("cannot quantize NaN weight")
        if math.isinf(w):
            return self.weight_inf if w > 0 else 0
        if w < 0.0:
            w = 0.0
        q = int(round(w / self.delta))
        return q if q <= self.weight_max_finite else self.weight_max_finite

    def quantize_gap_threshold(self, t: float) -> Number:
        """Convert a float gap threshold (nats) into the gap domain."""
        if not self.quantized:
            return float(t)
        q = int(round(t / self.delta))
        return min(max(q, 0), self.gap_max_finite)

    # ------------------------------------------------------------------
    # Domain widening: zero-extend, map the weight inf sentinel onto the wider one
    # ------------------------------------------------------------------
    def weight_to_gap(self, w: Number) -> Number:
        if not self.quantized:
            return w
        return self.gap_inf if w >= self.weight_inf else int(w)

    def weight_to_vw(self, w: Number) -> Number:
        if not self.quantized:
            return w
        return self.vw_inf if w >= self.weight_inf else int(w)

    # ------------------------------------------------------------------
    # Saturating adds (the only runtime arithmetic in the datapath)
    # ------------------------------------------------------------------
    def gap_add(self, a: Number, b: Number) -> Number:
        """Saturating add in the gap domain: inf absorbing, else clamp to gap_max_finite."""
        if not self.quantized:
            return a + b
        if a >= self.gap_inf or b >= self.gap_inf:
            return self.gap_inf
        s = a + b
        return s if s <= self.gap_max_finite else self.gap_max_finite

    def vw_add(self, a: Number, b: Number) -> Number:
        """Saturating add in the vw domain (same rules as gap_add)."""
        if not self.quantized:
            return a + b
        if a >= self.vw_inf or b >= self.vw_inf:
            return self.vw_inf
        s = a + b
        return s if s <= self.vw_max_finite else self.vw_max_finite

    # ------------------------------------------------------------------
    # Back to float (reporting only, never in the datapath)
    # ------------------------------------------------------------------
    def weight_to_float(self, w: Number) -> float:
        if not self.quantized:
            return float(w)
        return float('inf') if w >= self.weight_inf else w * self.delta

    def vw_to_float(self, v: Number) -> float:
        if not self.quantized:
            return float(v)
        return float('inf') if v >= self.vw_inf else v * self.delta

    def gap_to_float(self, g: Number) -> float:
        if not self.quantized:
            return float(g)
        return float('inf') if g >= self.gap_inf else g * self.delta

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        if not self.quantized:
            return "QuantConfig(float64)"
        return (f"QuantConfig(fixed f={self.frac_bits}, "
                f"Ww={self.weight_bits}, Wv={self.vw_bits}, "
                f"Wg={self.gap_bits})")
