// rref_engine.hpp - the whole RREF datapath: stages 1-3 plus the M_T store.
//
// One transaction = one IncrementalRREFGlobal.add_columns() call of the golden
// model: absorb up to m faults (one per cycle, in_last ends it) into the
// cluster formed by merging every slot they touch, and report the verdict.
// The stages chain on their valid signals (stage 1 out_valid -> stage 2 ->
// stage 3); the engine only muxes the M_T ports between stage 1 (while it
// runs) and stage 3 (from stage 2's out_valid through update_finish) and
// gates the verdict buses to zero when out_valid is low.
//
// Two completion events: out_valid = the verdict (N_L, cluster validity, the
// merge set) at stage 2's out_valid, two cycles after the last accepted beat
// (later with stage2_steps < m or late_verdict); out_update_finish = M_T
// committed.  One transaction in flight: the next may start the cycle after
// update_finish (checked in simulation, no in_ready).
//
// Parameters:
//   banks, depth   BankedRAM geometry; width = banks*depth is the pi index space
//   m              faults per transaction (bits_per_step)
//   n_clusters     C, the cluster-slot count
//   n_logical      L, the observable count
#pragma once

#include <systemc>

#include <cstdint>

#include "lib/banked_ram.hpp"
#include "pge/rref/stage1_merge_extend.hpp"
#include "pge/rref/stage2_classify.hpp"
#include "pge/rref/stage3_t_sweep.hpp"
#include "signals.hpp"

namespace emu {

// The engine's complete architectural state, tests and debug only: field for
// field IncrementalRREFGlobal's state (M_T is the raw array, no identity rule
// applied).
struct RREFState {
    std::vector<Bits> M_T;         // [width]
    Bits              b;           // PIVOT-FREE mask
    std::vector<Bits> b_L;         // [n_logical][width]
    Bits              s_prime;
    uint32_t          n_logical;   // N_L
    std::vector<Bits> det_mask;    // [n_clusters][width]
};

SC_MODULE(RREFEngine) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // active high

    // --- transaction stream: one fault per cycle, every input per-fault ---
    sc_core::sc_in<bool> in_valid;
    sc_core::sc_in<bool> in_last;    //         final fault of this transaction
    sc_core::sc_in<Bits> in_M;       // [width] this fault's checks
    sc_core::sc_in<Bits> in_c_idx;   // [C]     clusters this fault touches
    sc_core::sc_in<uint32_t> in_slot;  //       the slot that survives the merge
    sc_core::sc_in<Bits> in_named;   //         the slots of in_c_idx as a list (named_slots.hpp)
    sc_core::sc_in<Bits> in_s_new;   // [width] syndrome bits it brings in
    sc_core::sc_in<Bits> in_L_new;   // [L]     its logical effect

    // --- the verdict: one cycle, all three together; zero while out_valid is low ---
    sc_core::sc_out<bool>     out_valid;          // stage 2's out_valid
    sc_core::sc_out<uint32_t> out_n_logical;      // N_L, global for v1
    sc_core::sc_out<bool>     out_cluster_valid;  // (b & s' & det_mask) == 0
    sc_core::sc_out<Bits>     out_c_idx;          // [C] the merge set

    // --- separately: the sweep has committed and the engine is free ---
    sc_core::sc_out<bool>     out_update_finish;

    // named: entries of in_named (0 = n_clusters); slot_bits: slot number width
    // in it (0 = ceil(log2 n_clusters)); stage2_steps: classify steps per cycle
    // (must divide m; 0 = m); late_verdict: out_valid one cycle after the pivots.
    RREFEngine(sc_core::sc_module_name nm, int banks, int depth, int m,
               int n_clusters, int n_logical, int stage2_steps = 0, int named = 0,
               int slot_bits = 0, bool late_verdict = false);

    int banks() const { return banks_; }
    int width() const { return width_; }
    int m()     const { return m_; }

    // Tests and debug only: the state of the three modules (RREFState).
    RREFState debug_state() const;
    // Tests and debug only: overwrite column k of M_T.
    void debug_poke_column(int k, const Bits& word);

  private:
    void mux();    // combinational: memory port ownership
    void tick();   // clocked: sweep_active

    int banks_, depth_, width_, m_, n_clusters_, n_logical_;

    // --- submodules ---
    Stage1MergeExtend stage1_merge_extend_;
    Stage2Classify    stage2_classify_;
    Stage3TSweep      stage3_t_sweep_;
    BankedRAM         column_store_;              // M_T

    // --- stage 1 -> stage 2 ---
    sc_core::sc_signal<bool>                 stage1_out_valid_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>> stage1_out_M_prime_;   // [m]
    sc_core::sc_signal<Bits>                 stage1_out_det_mask_final_;
    sc_core::sc_signal<Bits>                 stage1_out_s_new_;
    sc_core::sc_signal<Bits>                 stage1_out_c_idx_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>> stage1_out_L_new_;     // [m]

    // --- stage 2 -> stage 3 ---
    sc_core::sc_signal<bool>                 stage2_out_valid_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>> stage2_out_pivot_bit_;  // [m]
    sc_core::sc_vector<sc_core::sc_signal<Bits>> stage2_out_pivot_mask_; // [m]
    sc_core::sc_signal<Bits>                 stage2_out_det_mask_final_;

    // Ungated; mux() qualifies these with out_valid on the way out.
    sc_core::sc_signal<uint32_t>             stage2_out_n_logical_;
    sc_core::sc_signal<bool>                 stage2_out_cluster_valid_;
    sc_core::sc_signal<bool>                 stage2_verdict_valid_;
    sc_core::sc_signal<bool>                 stage2_any_pivot_;

    // --- stage 3 ---
    sc_core::sc_signal<bool>                 stage3_update_finish_;

    // --- each stage's memory ports, and what the store actually sees ---
    sc_core::sc_vector<sc_core::sc_signal<bool>>     stage1_rd_en_, stage1_wr_en_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> stage1_rd_addr_, stage1_wr_addr_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>>     stage1_wr_data_;

    sc_core::sc_vector<sc_core::sc_signal<bool>>     stage3_rd_en_, stage3_wr_en_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> stage3_rd_addr_, stage3_wr_addr_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>>     stage3_wr_data_;

    sc_core::sc_vector<sc_core::sc_signal<bool>>     store_rd_en_, store_wr_en_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> store_rd_addr_, store_wr_addr_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>>     store_wr_data_, store_rd_data_;

    // Read by mux() and written by tick(): must be an sc_signal.
    sc_core::sc_signal<bool> sweep_active_;
};

}  // namespace emu
