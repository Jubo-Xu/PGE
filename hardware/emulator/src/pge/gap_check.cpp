// gap_check.cpp - see gap_check.hpp.
#include "pge/gap_check.hpp"

namespace emu {

GapCheck::GapCheck(sc_core::sc_module_name nm) : sc_core::sc_module(nm) {
    SC_METHOD(comb);
    sensitive << n_logical;
}

void GapCheck::comb() { reject.write(n_logical.read() != 0); }

}  // namespace emu
