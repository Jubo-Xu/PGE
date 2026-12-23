// exclusion_list.hpp - one bank's list of positions excluded this step.
//
// Each sweep's winner must be hidden from the later sweeps of the step
// without touching the available-bits table, so each bank keeps up to m-1
// entries {offset of the winner's check, one-hot of its position} and masks
// them out of the available word of a matching check (excluded_word).  The
// position is decoded once at fill; the live add is bypassed into
// excluded_word in the same cycle (the next sweep already reads).
// step_start and rst clear every entry.
//
// Parameters:
//   depth        checks per bank (offset range)
//   dmax         width of the one-hot (max check degree)
//   max_entries  m - 1
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "signals.hpp"

namespace emu {

SC_MODULE(ExclusionList) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    sc_core::sc_in<bool>     step_start;     // clear every entry

    sc_core::sc_in<bool>     add_valid;      // record the winner's position in this bank
    sc_core::sc_in<uint32_t> add_offset;
    sc_core::sc_in<uint32_t> add_position;

    sc_core::sc_in<uint32_t> q_offset;       // the check being read this cycle
    sc_core::sc_out<Bits>    excluded_word;  // [dmax], combinational, bypass included

    sc_core::sc_out<bool>    full;           // max_entries stored; another add is an error

    ExclusionList(sc_core::sc_module_name nm, int depth, int dmax, int max_entries);

    int max_entries() const { return max_entries_; }

    // tests and debug only
    int debug_count() const { return count_.read(); }

  private:
    void query();   // combinational
    void tick();    // clocked

    int depth_, dmax_, max_entries_;

    // Entries are sc_signal so query() can be sensitive to them.
    sc_core::sc_vector<sc_core::sc_signal<bool>>     valid_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> offset_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>>     onehot_;
    sc_core::sc_signal<int>                          count_;
};

}  // namespace emu
