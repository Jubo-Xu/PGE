// gap_check.hpp - the shot decision of the PGE top: reject or not.
//
// Pure combinational.  Binary gap: reject iff n_logical != 0; N_L never
// decreases within a shot, so the first non-zero value is final.  Golden
// model: compute_gap('binary') == -inf iff N_L > 0.
#pragma once

#include <systemc>

#include <cstdint>

namespace emu {

SC_MODULE(GapCheck) {
    sc_core::sc_in<uint32_t> n_logical;
    sc_core::sc_out<bool>    reject;

    explicit GapCheck(sc_core::sc_module_name nm);

  private:
    void comb();
};

}  // namespace emu
