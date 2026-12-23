// quant.hpp - fixed-point number system, mirroring pge_jit/quantization_hardware.py
// rule for rule (bit-identical to the golden model and the RTL).
//
// Three unsigned domains with resolution 2^-frac_bits nats: weight_bits (stored
// fault weight), vw_bits (virtual-weight datapath), gap_bits (gap datapath).
// All-ones = +inf sentinel, absorbing; finite + finite saturates to all-ones - 1.
// frac_bits < 0 = float mode (doubles).  Quant is the offline description;
// Num<FIXED> is the runtime policy the engine, RREF and frontier are templated on.
#pragma once

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace pge {

struct Quant {
    // frac_bits < 0 selects float mode; then the widths are unused.
    int frac_bits = -1;
    int weight_bits = 0;
    int vw_bits = 0;
    int gap_bits = 0;

    static Quant float64() { return Quant{}; }

    static Quant fixed(int frac_bits, int weight_bits, int gap_bits = -1, int vw_bits = -1) {
        if (frac_bits < 0) throw std::invalid_argument("frac_bits must be >= 0");
        if (weight_bits < 2) throw std::invalid_argument("weight_bits must be >= 2");
        if (gap_bits < 0) gap_bits = weight_bits;
        if (vw_bits < 0) vw_bits = gap_bits;
        if (gap_bits < weight_bits) throw std::invalid_argument("gap_bits must be >= weight_bits");
        if (vw_bits < weight_bits) throw std::invalid_argument("vw_bits must be >= weight_bits");
        if (gap_bits > 62 || vw_bits > 62) throw std::invalid_argument("domain widths above 62 bits are not supported");
        Quant q;
        q.frac_bits = frac_bits;
        q.weight_bits = weight_bits;
        q.gap_bits = gap_bits;
        q.vw_bits = vw_bits;
        return q;
    }

    bool quantized() const { return frac_bits >= 0; }
    double delta() const { return quantized() ? std::ldexp(1.0, -frac_bits) : 1.0; }

    // Sentinels and saturation targets of the three domains (fixed mode).
    int64_t weight_inf() const { return (int64_t(1) << weight_bits) - 1; }
    int64_t vw_inf() const { return (int64_t(1) << vw_bits) - 1; }
    int64_t gap_inf() const { return (int64_t(1) << gap_bits) - 1; }
    int64_t weight_max_finite() const { return weight_inf() - 1; }
    int64_t vw_max_finite() const { return vw_inf() - 1; }
    int64_t gap_max_finite() const { return gap_inf() - 1; }

    // Quantise a raw weight in nats; nearbyint = Python's half-to-even round.
    int64_t quantize_weight(double w) const {
        if (std::isnan(w)) throw std::invalid_argument("cannot quantize a NaN weight");
        if (std::isinf(w)) return w > 0 ? weight_inf() : 0;
        if (w < 0.0) w = 0.0;
        const double q = std::nearbyint(w / delta());
        const double hi = double(weight_max_finite());
        return q > hi ? weight_max_finite() : int64_t(q);
    }

    int64_t quantize_gap_threshold(double t) const {
        double q = std::nearbyint(t / delta());
        if (q < 0) q = 0;
        const double hi = double(gap_max_finite());
        return q > hi ? gap_max_finite() : int64_t(q);
    }

    // Domain widening: zero-extension plus the inf-sentinel remap.
    int64_t weight_to_gap(int64_t w) const { return w >= weight_inf() ? gap_inf() : w; }
    int64_t weight_to_vw(int64_t w) const { return w >= weight_inf() ? vw_inf() : w; }

    // Saturating adds (the only runtime arithmetic of the fixed datapath).
    int64_t gap_add(int64_t a, int64_t b) const {
        if (a >= gap_inf() || b >= gap_inf()) return gap_inf();
        const int64_t s = a + b;
        return s > gap_max_finite() ? gap_max_finite() : s;
    }
    int64_t vw_add(int64_t a, int64_t b) const {
        if (a >= vw_inf() || b >= vw_inf()) return vw_inf();
        const int64_t s = a + b;
        return s > vw_max_finite() ? vw_max_finite() : s;
    }

    // Back to float, for reporting only.
    double weight_to_float(int64_t w) const {
        return w >= weight_inf() ? std::numeric_limits<double>::infinity() : double(w) * delta();
    }
    double vw_to_float(int64_t v) const {
        return v >= vw_inf() ? std::numeric_limits<double>::infinity() : double(v) * delta();
    }
    double gap_to_float(int64_t g) const {
        return g >= gap_inf() ? std::numeric_limits<double>::infinity() : double(g) * delta();
    }

    std::string repr() const {
        if (!quantized()) return "Quant(float64)";
        return "Quant(fixed f=" + std::to_string(frac_bits) + ", Ww=" + std::to_string(weight_bits) +
               ", Wv=" + std::to_string(vw_bits) + ", Wg=" + std::to_string(gap_bits) + ")";
    }
};

// Runtime number policy: Val is the value type of both datapaths (vw and gap),
// which differ only in their saturation points.
template <bool FIXED>
struct Num;

template <>
struct Num<true> {
    using Val = int64_t;
    explicit Num(const Quant& q)
        : vw_inf_(q.vw_inf()), vw_max_(q.vw_max_finite()), gap_inf_(q.gap_inf()),
          gap_max_(q.gap_max_finite()), delta_(q.delta()) {
        if (!q.quantized()) throw std::invalid_argument("Num<fixed> needs a quantised Quant");
    }
    Val vw_inf() const { return vw_inf_; }
    Val gap_inf() const { return gap_inf_; }
    Val vw_add(Val a, Val b) const {
        if (a >= vw_inf_ || b >= vw_inf_) return vw_inf_;
        const Val s = a + b;
        return s > vw_max_ ? vw_max_ : s;
    }
    Val gap_add(Val a, Val b) const {
        if (a >= gap_inf_ || b >= gap_inf_) return gap_inf_;
        const Val s = a + b;
        return s > gap_max_ ? gap_max_ : s;
    }
    double vw_to_float(Val v) const { return v >= vw_inf_ ? std::numeric_limits<double>::infinity() : double(v) * delta_; }
    double gap_to_float(Val g) const { return g >= gap_inf_ ? std::numeric_limits<double>::infinity() : double(g) * delta_; }

private:
    Val vw_inf_, vw_max_, gap_inf_, gap_max_;
    double delta_;
};

template <>
struct Num<false> {
    using Val = double;
    explicit Num(const Quant& q) {
        if (q.quantized()) throw std::invalid_argument("Num<float> needs a float Quant");
    }
    Val vw_inf() const { return std::numeric_limits<double>::infinity(); }
    Val gap_inf() const { return std::numeric_limits<double>::infinity(); }
    Val vw_add(Val a, Val b) const { return a + b; }
    Val gap_add(Val a, Val b) const { return a + b; }
    double vw_to_float(Val v) const { return v; }
    double gap_to_float(Val g) const { return g; }
};

}  // namespace pge
