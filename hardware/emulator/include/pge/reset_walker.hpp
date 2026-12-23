// reset_walker.hpp - the per-shot rewrite schedule for the walked tables.
//
// Distributed RAM has no bulk reset, so every shot rewrites the per-check
// tables offset by offset (0..depth-1, every bank in the same cycle); the
// data comes from each bank.  The first write is in the start cycle; done is
// high with the last write, so the tables are readable the cycle after.  rst
// leaves the walker at offset 0 of a walk that then runs by itself;
// shot_reset starts the same walk via start.  start while walking is a
// simulation error.
//
// Parameters:
//   depth   words per bank; the walk is exactly depth cycles
#pragma once

#include <systemc>

#include <cstdint>

namespace emu {

SC_MODULE(ResetWalker) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    sc_core::sc_in<bool> start;

    sc_core::sc_out<bool>     wr_valid;    // this cycle writes wr_offset in every bank
    sc_core::sc_out<uint32_t> wr_offset;
    sc_core::sc_out<bool>     busy;        // start or walking
    sc_core::sc_out<bool>     done;        // with the last write

    ResetWalker(sc_core::sc_module_name nm, int depth);

    int depth() const { return depth_; }

  private:
    void comb();    // this cycle's write, from start or the counter
    void tick();    // advance the counter, track walking

    const int depth_;

    sc_core::sc_signal<bool>     walking_;   // a walk is in progress (after its start cycle)
    sc_core::sc_signal<uint32_t> next_;      // offset the counter writes next
};

}  // namespace emu
