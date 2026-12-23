// stage3_t_sweep.hpp - RREF transaction stage 3: the fused T update.
//
// The only stage that writes M_T.  For every column k in det_mask_final: v =
// M_T[k]; for j = 0..m-1: if (v & pivot_bit[j]) v ^= pivot_mask[j]; M_T[k] = v
// (one pass with an m-deep conditional-XOR chain; no det_mask masking needed,
// both pivots are subsets of det_mask_final).  One group per cycle, read-
// modify-write within the cycle: cycle 0 = in_valid (group 0 from
// in_det_mask_final, pivots from the inputs), later groups from the residual
// (BankAddrGen's next_mask), so a sweep takes max popcount per bank cycles.
// update_finish is high in the cycle presenting the last write data
// (combinational); that write commits on the closing edge and the next
// transaction may start the cycle after.  A transaction without pivots skips
// the sweep: update_finish in the in_valid cycle itself.
//
// Parameters:
//   banks, depth   BankedRAM geometry; width = banks*depth
//   m              pivot/mask pairs per transaction
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "pge/rref/bank_addr_gen.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(Stage3TSweep) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    // --- from stage 2, all valid for one cycle with in_valid ---
    // pre_*: the transaction's mask at least one cycle before in_valid; the RTL
    // prepares its first group from it, this model only checks it equals
    // in_det_mask_final on arrival.
    sc_core::sc_in<bool>                      pre_valid;
    sc_core::sc_in<Bits>                      pre_det_mask;        // [width]
    sc_core::sc_in<bool>                      in_valid;
    sc_core::sc_in<bool>                      in_any_pivot;   // some in_pivot_bit is set (stage 2)
    sc_core::sc_vector<sc_core::sc_in<Bits>>  in_pivot_bit;        // [m][width]
    sc_core::sc_vector<sc_core::sc_in<Bits>>  in_pivot_mask;       // [m][width]
    sc_core::sc_in<Bits>                      in_det_mask_final;   // [width]

    // High for exactly the cycle presenting the last write data (combinational);
    // the in_valid cycle itself for a transaction without pivots.
    sc_core::sc_out<bool>                     update_finish;

    // --- BankedRAM ports ---
    sc_core::sc_vector<sc_core::sc_out<bool>>     rd_en;
    sc_core::sc_vector<sc_core::sc_out<uint32_t>> rd_addr;
    sc_core::sc_vector<sc_core::sc_in<Bits>>      rd_data;
    sc_core::sc_vector<sc_core::sc_out<bool>>     wr_en;
    sc_core::sc_vector<sc_core::sc_out<uint32_t>> wr_addr;
    sc_core::sc_vector<sc_core::sc_out<Bits>>     wr_data;

    Stage3TSweep(sc_core::sc_module_name nm, int banks, int depth, int m);

    int banks() const { return banks_; }
    int width() const { return width_; }
    int m()     const { return m_; }

  private:
    void comb();      // combinational: the group, its read, its update, its write, update_finish
    void tick();      // clocked: residual, pivots, the sweeping flag

    // The mask this cycle's group is taken from: in_det_mask_final on arrival,
    // the residual afterwards (both processes derive it).
    Bits sweep_source() const;

    Bits pre_mask_;            // the mask handed over early (check only)
    bool pre_seen_ = false;

    // The pivots in force this cycle: the inputs on the arrival cycle, the
    // registers afterwards.
    Bits pivot_bit_now(int j) const;
    Bits pivot_mask_now(int j) const;
    bool any_pivot_now() const;

    // Apply the m pivot/mask pairs in force to one column, in order.
    Bits apply_pivots(const Bits& column) const;

    int banks_, depth_, width_, m_;

    BankAddrGen agen_;

    // Read by comb() and written by tick(): must be sc_signal.
    sc_core::sc_signal<bool>                          sweeping_;   // groups remain after this cycle
    sc_core::sc_signal<Bits>                          residual_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>>      pivot_bit_, pivot_mask_;
};

}  // namespace emu
