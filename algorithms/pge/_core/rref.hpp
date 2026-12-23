// rref.hpp - detector-indexed GF(2) RREF of one shot: is a fault's column in
// the span of the cluster's columns, and if so what does the null vector weigh
// and flip (counterpart of the hardware's RREFEngine).
//
// State over the W detectors as W-bit masks: T (one column per detector, the
// reduced basis; m' = T h_j), b (free rows), s' (reduced syndrome), b_L[l]
// (pivot rows flipping observable l), pivot_weight / pivot_fault per pivot row.
// T is block diagonal over the clusters, so a cluster's columns are touched
// only over the word span [lo, hi] of its rows.  One growth step:
// begin_step(n); add_column(...) per fault; apply(cols, lo, hi) sweeps the
// queued row operations over the cluster's columns.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "bits.hpp"
#include "model.hpp"
#include "quant.hpp"

namespace pge {

template <bool FIXED>
class Rref {
public:
    using Val = typename Num<FIXED>::Val;

    // Result of add_column; gap is unspecified for a dependent column with
    // flip == 0 unless its fault ids were recorded.
    struct Column {
        bool independent;
        uint64_t flip;
        Val gap;
    };

    Rref(const Model& m, const Num<FIXED>& num) : m_(m), num_(num) {
        W_ = m.n_det;
        WW_ = (W_ + 63) / 64;
        n_obs_ = m.n_obs;
        w_gap_.resize(m.n_faults);
        for (int32_t j = 0; j < m.n_faults; ++j) {
            if constexpr (FIXED) w_gap_[j] = m.quant.weight_to_gap(m.weight_gap_q[j]);
            else w_gap_[j] = m.weight_raw[j];
        }
        T_.assign(size_t(W_) * WW_, 0);
        for (int32_t c = 0; c < W_; ++c) T_[size_t(c) * WW_ + (c >> 6)] = uint64_t(1) << (c & 63);
        b_.assign(WW_, 0);
        sp_.assign(WW_, 0);
        bL_.assign(size_t(n_obs_) * WW_, 0);
        pivot_weight_.assign(W_, Val{});
        pivot_fault_.assign(W_, -1);
        mprime_.assign(WW_, 0);
        touched_mark_.assign(W_, 0);
        touched_cols_.reserve(256);
    }

    // Start a shot with an empty syndrome; detectors fire later through fire().
    void reset() {
        for (int32_t c : touched_cols_) {
            uint64_t* col = T_.data() + size_t(c) * WW_;
            std::memset(col, 0, sizeof(uint64_t) * WW_);
            col[c >> 6] = uint64_t(1) << (c & 63);
        }
        touched_cols_.clear();
        if (++touched_gen_ == 0) {
            std::fill(touched_mark_.begin(), touched_mark_.end(), 0);
            touched_gen_ = 1;
        }
        const uint64_t tail = (W_ & 63) ? (uint64_t(1) << (W_ & 63)) - 1 : ~uint64_t(0);
        std::fill(b_.begin(), b_.end(), ~uint64_t(0));
        b_[WW_ - 1] = tail;
        std::memset(sp_.data(), 0, sizeof(uint64_t) * WW_);
        std::fill(bL_.begin(), bL_.end(), 0);
        // pivot_weight / pivot_fault: only pivot rows of the current shot are read.
    }

    // Detector d fired (its round just arrived).  No cluster holds a detector
    // of an unarrived round, so T's column d is still a unit vector: s' ^= e_d.
    void fire(int32_t d) { bits::set(sp_.data(), d); }

    // Prior weight of a fault in the gap domain.
    Val weight(int32_t j) const { return w_gap_[j]; }

    // A cluster's syndrome is explained when no free row of it is set in s'.
    bool syndrome_valid(const std::vector<int32_t>& dets) const {
        for (int32_t d : dets)
            if (bits::get(b_.data(), d) && bits::get(sp_.data(), d)) return false;
        return true;
    }

    // Begin a growth step of at most `max_columns` faults.
    void begin_step(int max_columns) {
        ops_.clear();
        op_masks_.resize(size_t(max_columns) * WW_);
    }

    // Classify fault j's column against the cluster whose rows span words
    // [lo, hi].  `faults` != nullptr records the null vector's fault ids (the
    // fault first, then the pivot faults); logical_only: only when it flips.
    Column add_column(int32_t j, int32_t lo, int32_t hi, std::vector<int32_t>* faults, bool logical_only) {
        uint64_t* mp = mprime_.data();
        for (int32_t w = lo; w <= hi; ++w) mp[w] = 0;
        for (int32_t k = m_.fault_det_ptr[j]; k < m_.fault_det_ptr[j + 1]; ++k) {
            const uint64_t* col = T_.data() + size_t(m_.fault_det[k]) * WW_;
            for (int32_t w = lo; w <= hi; ++w) mp[w] ^= col[w];
        }
        for (const RowOp& op : ops_) {
            if (!bits::get(mp, op.pivot)) continue;
            const uint64_t* mask = op_masks_.data() + op.mask;
            for (int32_t w = lo; w <= hi; ++w) mp[w] ^= mask[w];
        }
        int32_t pivot = -1;
        for (int32_t w = lo; w <= hi; ++w) {
            const uint64_t cand = b_[w] & mp[w];
            if (cand) { pivot = (w << 6) + bits::ctz(cand); break; }
        }
        const uint64_t Lj = m_.obs_mask[j];

        if (pivot >= 0) {
            // Independent: new pivot row; its row operation is queued for the sweep.
            const size_t off = ops_.size() * WW_;
            uint64_t* mask = op_masks_.data() + off;
            for (int32_t w = lo; w <= hi; ++w) mask[w] = mp[w];
            bits::clear(mask, pivot);
            ops_.push_back({pivot, off});
            if (bits::get(sp_.data(), pivot))
                for (int32_t w = lo; w <= hi; ++w) sp_[w] ^= mask[w];
            bits::clear(b_.data(), pivot);
            for (int l = 0; l < n_obs_; ++l)
                if ((Lj >> l) & 1) bits::set(bL_.data() + size_t(l) * WW_, pivot);
            pivot_weight_[pivot] = w_gap_[j];
            pivot_fault_[pivot] = j;
            return {true, 0, Val{}};
        }

        // Dependent: every set bit of m' is a pivot row of the null vector.
        uint64_t flip = 0;
        for (int l = 0; l < n_obs_; ++l) {
            const uint64_t* bl = bL_.data() + size_t(l) * WW_;
            int par = 0;
            for (int32_t w = lo; w <= hi; ++w) par ^= bits::popcount(bl[w] & mp[w]) & 1;
            if (par ^ int((Lj >> l) & 1)) flip |= uint64_t(1) << l;
        }
        const bool record = faults && (flip != 0 || !logical_only);
        Val gap = w_gap_[j];
        if (record) faults->push_back(j);
        if (flip != 0 || record) {
            for (int32_t w = lo; w <= hi; ++w) {
                uint64_t word = mp[w];
                while (word) {
                    const int32_t r = (w << 6) + bits::ctz(word);
                    word &= word - 1;
                    gap = num_.gap_add(gap, pivot_weight_[r]);
                    if (record) faults->push_back(pivot_fault_[r]);
                }
            }
        }
        return {false, flip, gap};
    }

    // Apply the step's queued row operations to the columns `cols` of T.
    void apply(const std::vector<int32_t>& cols, int32_t lo, int32_t hi) {
        if (ops_.empty()) return;
        for (int32_t d : cols) {
            uint64_t* col = T_.data() + size_t(d) * WW_;
            bool touched = false;
            for (const RowOp& op : ops_) {
                if (!bits::get(col, op.pivot)) continue;
                const uint64_t* mask = op_masks_.data() + op.mask;
                for (int32_t w = lo; w <= hi; ++w) col[w] ^= mask[w];
                touched = true;
            }
            if (touched && touched_mark_[d] != touched_gen_) {
                touched_mark_[d] = touched_gen_;
                touched_cols_.push_back(d);
            }
        }
    }

private:
    struct RowOp {
        int32_t pivot;
        size_t mask;      // offset into op_masks_
    };

    const Model& m_;
    Num<FIXED> num_;
    int32_t W_ = 0, WW_ = 0, n_obs_ = 0;
    std::vector<Val> w_gap_;

    std::vector<uint64_t> T_, b_, sp_, bL_;
    std::vector<Val> pivot_weight_;
    std::vector<int32_t> pivot_fault_;

    std::vector<uint64_t> mprime_, op_masks_;
    std::vector<RowOp> ops_;
    std::vector<int32_t> touched_cols_;
    std::vector<uint32_t> touched_mark_;
    uint32_t touched_gen_ = 1;
};

}  // namespace pge
