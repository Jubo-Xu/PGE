// fault_check.hpp - the per-winner decision of the grow block.
//
// Pure combinational, evaluated in the winner cycle from Scan's winner,
// GrowTables' lookup of the same cycle and the step's context; every output
// is 0 unless winner_valid.  future = found && ready_round > current_round
// (the winner is dropped); absorb = found && !future.  On absorb: partners =
// the owner slots of the winner's checks other than slot, c_idx = partners |
// one-hot(slot), l_bits = the L bits of winner_info; pause_valid / pause_round
// = ready_round when future, else the max unpause_round over paused partners
// (a paused partner is still merged).  Golden model: _grow_one_step.
// Simulation error: owner_valid with owner_slot >= C.
//
// Parameters:
//   entries     owner entries (checks per fault)
//   slot_bits   cluster slot width
//   clusters    C
//   n_obs       L bits in winner_info
//   round_bits  ready_round / current_round / unpause_round width
#pragma once

#include <systemc>

#include <cstdint>

#include "pge/named_slots.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(FaultCheck) {
    // Scan's winner
    sc_core::sc_in<bool> winner_valid;
    sc_core::sc_in<bool> winner_found;
    sc_core::sc_in<Bits> winner_info;        // [n_obs + round_bits]

    // GrowTables' lookup of the same cycle
    sc_core::sc_vector<sc_core::sc_in<bool>>     owner_valid;   // [entries] per fault-word entry
    sc_core::sc_vector<sc_core::sc_in<uint32_t>> owner_slot;    // [entries]

    // the step's context
    sc_core::sc_in<uint32_t> slot;
    sc_core::sc_in<uint32_t> current_round;
    sc_core::sc_vector<sc_core::sc_in<bool>>     paused;          // [C]
    sc_core::sc_vector<sc_core::sc_in<uint32_t>> unpause_round;   // [C]

    // decision
    sc_core::sc_out<bool>     future;
    sc_core::sc_out<bool>     absorb;
    sc_core::sc_out<Bits>     partners;      // [C]
    sc_core::sc_out<Bits>     c_idx;         // [C]
    // absorb only: c_idx as a list (named_slots.hpp): entry i = owner_slot[i] if
    // a partner, entry `entries` = slot
    sc_core::sc_out<Bits>     named;         // [(entries + 1) * (1 + slot_bits)]
    sc_core::sc_out<Bits>     l_bits;        // [n_obs]
    sc_core::sc_out<bool>     pause_valid;
    sc_core::sc_out<uint32_t> pause_round;

    FaultCheck(sc_core::sc_module_name nm, int entries, int slot_bits, int clusters,
               int n_obs, int round_bits);

    int entries() const { return banks_; }   // owner entries = checks per fault
    int named_entries() const { return banks_ + 1; }
    int clusters() const { return clusters_; }

  private:
    void comb();

    const int banks_, slot_bits_, clusters_, n_obs_, round_bits_;
};

}  // namespace emu
