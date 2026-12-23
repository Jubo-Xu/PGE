// stage1_merge_extend.hpp - RREF transaction stage 1: merge, extend, build M'.
//
// Absorbs up to m faults, one per cycle, every input per fault; in_last ends
// the transaction (no start flag).  Per fault i: cluster_mask |= OR(det_mask[c]
// : c in c_idx_i), new_i = M_i & ~absorbed (checks no cluster has yet), old_i
// = M_i & absorbed; the old columns are read from M_T in the fault's own cycle
// (asynchronous store) and folded at the edge, the new columns are written as
// e_k (idempotent plain write) and contributed as `^ new_i` instead of being
// read.  At in_last: det_mask_final = cluster_mask | all_new, M'_i = XOR(old
// columns) ^ new_i, every check of det_mask_final labelled with in_slot,
// absorbed |= det_mask_final; out_valid and all outputs in the next cycle.
// The unused slots of a short transaction are zero (M'_i = 0 and L_new_i = 0
// make stage 2 take the dependent branch with no flip).  n cycles for n
// faults, no stall, no state machine: n_faults is the only control state.
// Transactions are sequential (stage 3 writes M_T).  Golden model: the merge
// and extension part of IncrementalRREFGlobal.add_columns().
//
// Parameters:
//   banks, depth   BankedRAM geometry; width = banks*depth is the pi index space
//   m              faults per transaction (bits_per_step)
//   n_clusters     C, the cluster-slot count
//   n_logical      L, the observable count
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "pge/rref/bank_addr_gen.hpp"
#include "pge/named_slots.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(Stage1MergeExtend) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // asynchronous, active high

    // --- transaction stream: one fault per cycle, all inputs per-fault ---
    sc_core::sc_in<bool> in_valid;
    sc_core::sc_in<bool> in_last;    //         final fault of this transaction
    sc_core::sc_in<Bits> in_M;       // [width] this fault's checks
    sc_core::sc_in<Bits> in_c_idx;   // [C]     clusters this fault touches
    sc_core::sc_in<uint32_t> in_slot;  //       the slot that survives the merge; the same on every beat
    // The slots of in_c_idx as a short list; must name exactly those slots
    // (checked in simulation).
    sc_core::sc_in<Bits> in_named;   // [named * (1 + slot bits)]
    sc_core::sc_in<Bits> in_s_new;   // [width] syndrome bits it brings in
    sc_core::sc_in<Bits> in_L_new;   // [L]     its logical effect

    // --- to stage 2, all valid for one cycle with out_valid ---
    sc_core::sc_out<bool>                       out_valid;
    sc_core::sc_vector<sc_core::sc_out<Bits>>   out_M_prime;         // [m][width]
    sc_core::sc_out<Bits>                       out_det_mask_final;  // [width]
    sc_core::sc_out<Bits>                       out_s_new;           // [width] accumulated
    sc_core::sc_out<Bits>                       out_c_idx;           // [C] accumulated
    sc_core::sc_vector<sc_core::sc_out<Bits>>   out_L_new;           // [m][L]

    // --- BankedRAM ports ---
    sc_core::sc_vector<sc_core::sc_out<bool>>     rd_en;
    sc_core::sc_vector<sc_core::sc_out<uint32_t>> rd_addr;
    sc_core::sc_vector<sc_core::sc_in<Bits>>      rd_data;
    sc_core::sc_vector<sc_core::sc_out<bool>>     wr_en;
    sc_core::sc_vector<sc_core::sc_out<uint32_t>> wr_addr;
    sc_core::sc_vector<sc_core::sc_out<Bits>>     wr_data;

    Stage1MergeExtend(sc_core::sc_module_name nm, int banks, int depth, int m,
                      int n_clusters, int n_logical, int named = 0, int slot_bits = 0);
    // named: entries of in_named (0 = n_clusters); slot_bits: slot number width (0 = ceil(log2 n_clusters))

    int banks() const { return banks_; }
    int width() const { return width_; }
    int m()     const { return m_; }

    // Tests and debug only: the row of a slot (every absorbed check labelled with it).
    Bits debug_det_mask(int cluster) const {
        Bits row(width_);
        for (int k = 0; k < width_; ++k)
            if (absorbed_[k] && check_label_[k] == uint32_t(cluster)) row[k] = 1;
        return row;
    }

  private:
    void comb();                  // combinational: drive the memory ports
    void tick();                  // clocked: fold, accumulate, complete on in_last

    // This fault's cluster mask and its new/old split, from the registers plus
    // the live inputs (both processes derive it).
    void split_checks(Bits& cluster_now, Bits& new_i) const;
    void accept_fault();          // fold this cycle's fault AND its columns into the registers
    void complete_transaction();  // emit M', commit det_mask, clear for the next
    void clear_transaction_state();  // accumulators AND per-fault registers

    int banks_, depth_, width_, m_, n_clusters_, n_logical_, named_, slot_bits_;

    BankAddrGen agen_;

    // One slot number per check (clusters are disjoint): the mask of slot c is
    // {k : absorbed_[k] && check_label_[k] == c}; no reset.
    std::vector<uint32_t> check_label_;   // [width]
    Bits                  absorbed_;      // [width] checks some cluster has: the old/new split
    uint32_t              first_slot_;    // in_slot of the transaction's first beat (check only)

    // Per-transaction accumulators.
    Bits cluster_mask_;   // union of the selected clusters' detector masks
    Bits all_new_;        // every check this transaction newly absorbed
    Bits all_s_new_;      // every syndrome bit it brought in
    Bits all_c_idx_;      // every cluster it touched

    // Per-fault state, held until the transaction completes.
    std::vector<Bits> M_per_fault_, new_per_fault_, read_xor_, L_per_fault_;

    int n_faults_;   // faults accepted so far in this transaction

    // bank_mask_[b] selects the pi indices of bank b (constant).
    std::vector<Bits> bank_mask_;     // [banks][width]
};

}  // namespace emu
