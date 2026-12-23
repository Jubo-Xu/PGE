// running_min.hpp - the scan's sink: the best candidate of the sweep so far.
//
// Keeps the smallest (vw, fault) candidate (the golden model's key).  On the
// marker (in_last) the best is the winner: winner_valid pulses for one cycle,
// the cycle after the marker, with winner_*; otherwise winner_valid is low
// and winner_* zero.  winner_found low = the sweep saw no candidate.  Whenever
// a candidate replaces the best, fetch_valid / fetch_fault are raised
// combinationally in the same cycle (the fault-word prefetch).  The best
// clears on the marker edge; rst clears the best and the winner outputs.
#pragma once

#include <systemc>

#include <cstdint>

namespace emu {

SC_MODULE(RunningMin) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    // from the minimum tree
    sc_core::sc_in<bool>     cand_valid;
    sc_core::sc_in<uint32_t> cand_vw;
    sc_core::sc_in<uint32_t> cand_fault;
    sc_core::sc_in<bool>     in_last;

    // prefetch request, combinational
    sc_core::sc_out<bool>     fetch_valid;
    sc_core::sc_out<uint32_t> fetch_fault;

    // the sweep's result, one cycle after the marker
    sc_core::sc_out<bool>     winner_valid;
    sc_core::sc_out<bool>     winner_found;
    sc_core::sc_out<uint32_t> winner_vw;
    sc_core::sc_out<uint32_t> winner_fault;

    RunningMin(sc_core::sc_module_name nm);

  private:
    void comb();    // replace decision -> fetch request
    void tick();    // best register, winner outputs

    bool replaces() const;      // does this cycle's candidate beat the best?

    sc_core::sc_signal<bool>     best_valid_;
    sc_core::sc_signal<uint32_t> best_vw_, best_fault_;
};

}  // namespace emu
