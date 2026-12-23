#include "pge/rref/stage2_classify.hpp"

#include <stdexcept>

#include "log.hpp"

namespace emu {

Stage2Classify::Stage2Classify(sc_core::sc_module_name nm, int width, int m,
                               int n_obs, int steps_per_cycle, bool late_verdict)
    : sc_core::sc_module(nm),
      in_M_prime("in_M_prime", m),
      in_L_new("in_L_new", m),
      out_pivot_bit("out_pivot_bit", m),
      out_pivot_mask("out_pivot_mask", m),
      width_(width), m_(m), n_obs_(n_obs),
      steps_per_cycle_(steps_per_cycle > 0 ? steps_per_cycle : m),
      late_verdict_(late_verdict) {
    if (width < 1) throw std::invalid_argument("Stage2: width must be >= 1");
    if (m < 1)     throw std::invalid_argument("Stage2: m must be >= 1");
    if (n_obs < 1) throw std::invalid_argument("Stage2: n_obs must be >= 1");
    if (steps_per_cycle_ > m || m % steps_per_cycle_ != 0)
        throw std::invalid_argument("Stage2: steps_per_cycle must divide m");

    s_prime_ = Bits(width_);
    b_       = Bits(width_, 1);          // pivot-free everywhere; see the header
    b_L_.assign(n_obs_, Bits(width_));
    n_logical_errors_ = 0;
    work_col_.assign(m_, Bits(width_));
    work_L_.assign(m_, Bits(n_obs_));
    work_det_  = Bits(width_);
    next_step_ = 0;

    SC_HAS_PROCESS(Stage2Classify);
    // Clock only: rst is read as data inside (synchronous reset).
    SC_METHOD(tick);
    sensitive << clk.pos();
    dont_initialize();
}

// Lowest set row of cand = det & b & col, without materialising the vector.
int Stage2Classify::lowest_candidate_row(const Bits& det, const Bits& b,
                                         const Bits& col) const {
    for (int i = 0; i < width_; ++i)
        if (det[i] && b[i] && col[i]) return i;
    return -1;
}

void Stage2Classify::tick() {
    if (rst.read()) {
        s_prime_ = Bits(width_);
        b_       = Bits(width_, 1);
        b_L_.assign(n_obs_, Bits(width_));
        n_logical_errors_ = 0;
        next_step_ = 0;

        out_valid.write(false);
        for (int j = 0; j < m_; ++j) {
            out_pivot_bit[j].write(Bits(width_));
            out_pivot_mask[j].write(Bits(width_));
        }
        out_det_mask_final.write(Bits(width_));
        out_n_logical.write(0);
        out_cluster_valid.write(false);
        out_verdict_valid.write(false);
        verdict_due_ = false;
        return;
    }

    // Late verdict: the cycle after the last group, from the state it left
    // (before anything this cycle changes it).
    out_verdict_valid.write(false);
    if (late_verdict_ && verdict_due_) {
        verdict_due_ = false;
        bool cluster_valid = true;
        for (int i = 0; i < width_ && cluster_valid; ++i)
            if (b_[i] && s_prime_[i] && work_det_[i]) cluster_valid = false;
        out_n_logical.write(n_logical_errors_);
        out_cluster_valid.write(cluster_valid);
        out_verdict_valid.write(true);
    }

    const bool start = in_valid.read();
    const bool busy  = next_step_ > 0;       // a later group of steps is due
    if (start && busy)
        log_error(name(), "in_valid while a transaction is still being classified");
    if (!start && !busy) {
        out_valid.write(false);
        return;
    }

    // First cycle: the steps run from stage 1's outputs; the working registers
    // keep columns, L_new and the mask for the later groups.
    int first = next_step_;
    if (!busy) {
        first = 0;
        for (int j = 0; j < m_; ++j) {
            work_col_[j] = in_M_prime[j].read();
            work_L_[j]   = in_L_new[j].read();
        }
        work_det_ = in_det_mask_final.read();
        out_det_mask_final.write(work_det_);
        any_pivot_ = false;

        // Extension: only newly absorbed rows take a raw syndrome bit. Stage 1
        // has already restricted in_s_new to those rows.
        const Bits s_new = in_s_new.read();
        for (int i = 0; i < width_; ++i)
            if (s_new[i]) s_prime_[i] = 1;
    }

    // This cycle's group of steps; the state registers are updated in place.
    const int end = first + steps_per_cycle_;
    for (int j = first; j < end; ++j) {
        const Bits& L_new_j   = work_L_[j];
        const int   pivot_row = lowest_candidate_row(work_det_, b_, work_col_[j]);

        if (pivot_row < 0) {
            // Dependent: a logical error iff the implied null vector flips
            // some observable.
            bool flip = false;
            for (int l = 0; l < n_obs_ && !flip; ++l) {
                int parity = 0;
                for (int i = 0; i < width_; ++i)
                    if (b_L_[l][i] && work_col_[j][i]) parity ^= 1;
                if (parity ^ (L_new_j[l] ? 1 : 0)) flip = true;
            }
            if (flip) ++n_logical_errors_;
            out_pivot_bit[j].write(Bits(width_));    // pivot and mask stay zero
            out_pivot_mask[j].write(Bits(width_));
            continue;
        }

        // Independent. The pivot is a single row, so every test against it
        // below is one lookup rather than a scan.
        Bits pivot_bit(width_);
        pivot_bit[pivot_row] = 1;
        Bits row_mask = work_col_[j];
        row_mask[pivot_row] = 0;         // row_mask = M'[j] ^ pivot_bit

        // Later columns of this batch see the row operation.
        for (int k = j + 1; k < m_; ++k)
            if (work_col_[k][pivot_row])
                for (int i = 0; i < width_; ++i) work_col_[k][i] ^= row_mask[i];

        if (s_prime_[pivot_row])
            for (int i = 0; i < width_; ++i) s_prime_[i] ^= row_mask[i];

        for (int l = 0; l < n_obs_; ++l)
            if (L_new_j[l]) b_L_[l][pivot_row] = 1;

        b_[pivot_row] = 0;               // the row now has a pivot

        out_pivot_bit[j].write(pivot_bit);
        out_pivot_mask[j].write(row_mask);
        any_pivot_ = true;
    }
    out_any_pivot.write(any_pivot_);

    if (end < m_) {                      // more groups to come
        next_step_ = end;
        out_valid.write(false);
        return;
    }
    next_step_ = 0;

    if (late_verdict_) {                 // pivots now, the verdict next cycle
        verdict_due_ = true;
        out_valid.write(true);
        return;
    }

    // cluster_valid from the post-transaction b and s' (the model's is_valid()).
    bool cluster_valid = true;
    for (int i = 0; i < width_ && cluster_valid; ++i)
        if (b_[i] && s_prime_[i] && work_det_[i]) cluster_valid = false;

    out_n_logical.write(n_logical_errors_);
    out_cluster_valid.write(cluster_valid);
    out_valid.write(true);
    out_verdict_valid.write(true);
}

}  // namespace emu
