// boundary_stepper.hpp - the scan's source: walks a boundary mask bank by bank.
//
// Holds the checks still to visit and hands each bank its lowest remaining
// offset every cycle through BankAddrGen.  The first checks issue in the
// sweep_start cycle itself (mask taken from boundary_mask, from the register
// afterwards); last_issue flags the cycle issuing the final checks and pulses
// even for an empty boundary.  sweep_start while busy is a simulation error.
//
// Parameters:
//   banks, depth   BankAddrGen geometry; width = banks * depth
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "pge/rref/bank_addr_gen.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(BoundaryStepper) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    sc_core::sc_in<bool> sweep_start;
    sc_core::sc_in<Bits> boundary_mask;     // [width], read only while sweep_start

    sc_core::sc_out<Bits>                          issue_valid;    // [banks]
    sc_core::sc_vector<sc_core::sc_out<uint32_t>>  issue_offset;   // [banks]
    sc_core::sc_out<bool>                          last_issue;
    sc_core::sc_out<bool>                          busy;

    BoundaryStepper(sc_core::sc_module_name nm, int banks, int depth);

    int banks() const { return gen_.banks(); }
    int width() const { return gen_.width(); }

  private:
    void comb();    // this cycle's issue, from boundary_mask or the register
    void tick();    // register the cleared mask, track busy

    BankAddrGen gen_;

    sc_core::sc_signal<Bits> remaining_;     // checks still to issue
    sc_core::sc_signal<bool> active_;        // a sweep is in progress (after its start cycle)
    sc_core::sc_signal<Bits> next_remaining_; // comb -> tick
    sc_core::sc_signal<bool> last_now_;       // comb -> tick
};

}  // namespace emu
