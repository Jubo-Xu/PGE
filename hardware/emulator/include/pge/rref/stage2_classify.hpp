// stage2_classify.hpp - RREF transaction stage 2: classify, pivot, update state.
//
// Takes the m transformed columns from stage 1, classifies each, updates s',
// b (the pivot-free mask, resets to all ones), b_L and N_L, and hands stage 3
// the pivot / mask pairs.  Never touches M_T; bank-agnostic.  Per step j:
// cand = det_mask_final & b & M'[j]; cand == 0 -> dependent, flip = OR_l
// (parity(b_L[l] & M'[j]) ^ L_new[l][j]), N_L += flip, no pivot; otherwise
// pivot_bit = lowest bit of cand, mask = M'[j] ^ pivot_bit, later columns and
// s' with the pivot bit set get ^= mask, b_L[l] |= pivot_bit where L_new[l][j],
// b &= ~pivot_bit.  cluster_valid = (b & s' & det_mask_final) == 0 after the
// last step (the model's is_valid() after add_columns()).
//
// Timing: steps_per_cycle steps per cycle, the first group in the in_valid
// cycle from the inputs, later groups from working registers; in_valid in
// cycle N gives out_valid in N + m / steps_per_cycle (steps_per_cycle = m:
// N + 1).  Pivot outputs hold until the next transaction; the verdict buses
// hold and must be qualified with out_verdict_valid.  in_valid while a
// transaction is in progress is an error.
//
// Parameters:
//   width    the pi index space (banks*depth upstream, but irrelevant here)
//   m        columns per transaction
//   n_obs    L, the observable count
//   steps_per_cycle   steps evaluated per clock cycle; must divide m; 0 = m
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "signals.hpp"

namespace emu {

SC_MODULE(Stage2Classify) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    // --- from stage 1, all valid for one cycle with in_valid ---
    sc_core::sc_in<bool>                        in_valid;
    sc_core::sc_vector<sc_core::sc_in<Bits>>    in_M_prime;          // [m][width]
    sc_core::sc_in<Bits>                        in_det_mask_final;   // [width]
    sc_core::sc_in<Bits>                        in_s_new;            // [width]
    sc_core::sc_vector<sc_core::sc_in<Bits>>    in_L_new;            // [m][n_obs]

    // --- to stage 3, all valid for one cycle with out_valid ---
    sc_core::sc_out<bool>                       out_valid;
    sc_core::sc_vector<sc_core::sc_out<Bits>>   out_pivot_bit;       // [m][width]
    sc_core::sc_vector<sc_core::sc_out<Bits>>   out_pivot_mask;      // [m][width]
    sc_core::sc_out<Bits>                       out_det_mask_final;  // [width]
    sc_core::sc_out<bool>                       out_any_pivot;       // some step found a pivot

    // --- the transaction's verdict (hold after out_valid drops; RREFEngine gates them) ---
    sc_core::sc_out<uint32_t>                   out_n_logical;       // N_L
    sc_core::sc_out<bool>                       out_cluster_valid;
    // The verdict is valid in this cycle: out_valid itself, or one cycle later
    // with late_verdict (validity test from the state registers).
    sc_core::sc_out<bool>                       out_verdict_valid;

    Stage2Classify(sc_core::sc_module_name nm, int width, int m, int n_obs,
                   int steps_per_cycle = 0, bool late_verdict = false);

    int width() const { return width_; }
    int m()     const { return m_; }
    int n_obs() const { return n_obs_; }
    int steps_per_cycle() const { return steps_per_cycle_; }
    int cycles() const { return m_ / steps_per_cycle_; }   // in_valid -> out_valid

    // Tests and debug only: the model's b / s_prime / b_L / N_L.
    const Bits& debug_b()        const { return b_; }
    const Bits& debug_s_prime()  const { return s_prime_; }
    const Bits& debug_b_L(int observable) const { return b_L_[observable]; }
    uint32_t    debug_n_logical() const { return n_logical_errors_; }

  private:
    void tick();

    // Index of the lowest row of cand = det & b & col, or -1 if there is none.
    int lowest_candidate_row(const Bits& det, const Bits& b,
                             const Bits& col) const;

    int width_, m_, n_obs_, steps_per_cycle_;

    Bits              s_prime_;   // syndrome carried through the reduction
    Bits              b_;         // PIVOT-FREE mask; resets to all ones
    std::vector<Bits> b_L_;       // [n_obs][width]
    uint32_t          n_logical_errors_;   // N_L, global for v1

    // the transaction in progress (steps_per_cycle < m)
    std::vector<Bits> work_col_;  // [m][width] columns, row operations applied so far
    std::vector<Bits> work_L_;    // [m][n_obs]
    Bits              work_det_;  // det_mask_final
    int               next_step_; // first step of the next group; 0 = idle
    bool              late_verdict_;
    bool              any_pivot_ = false;     // some step of this transaction found a pivot
    bool              verdict_due_ = false;   // late verdict: the last group ran in the previous cycle
};

}  // namespace emu
