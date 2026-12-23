#include "pge/running_min.hpp"

namespace emu {

RunningMin::RunningMin(sc_core::sc_module_name nm) : sc_core::sc_module(nm) {
    SC_METHOD(comb);
    sensitive << cand_valid << cand_vw << cand_fault
              << best_valid_ << best_vw_ << best_fault_;

    SC_METHOD(tick);
    sensitive << clk.pos();     // clock only; rst read as data inside
}

bool RunningMin::replaces() const {
    if (!cand_valid.read()) return false;
    if (!best_valid_.read()) return true;
    const uint32_t cv = cand_vw.read(), cf = cand_fault.read();
    const uint32_t bv = best_vw_.read(), bf = best_fault_.read();
    return cv < bv || (cv == bv && cf < bf);
}

void RunningMin::comb() {
    const bool r = replaces();
    fetch_valid.write(r);
    fetch_fault.write(r ? cand_fault.read() : 0);
}

void RunningMin::tick() {
    if (rst.read()) {
        best_valid_.write(false);
        best_vw_.write(0);
        best_fault_.write(0);
        winner_valid.write(false);
        winner_found.write(false);
        winner_vw.write(0);
        winner_fault.write(0);
        return;
    }

    const bool r = replaces();
    const bool found = r || best_valid_.read();
    const uint32_t vw    = r ? cand_vw.read()    : best_vw_.read();
    const uint32_t fault = r ? cand_fault.read() : best_fault_.read();

    if (in_last.read()) {
        // The sweep is decided: report it and clear for the next one.
        winner_valid.write(true);
        winner_found.write(found);
        winner_vw.write(found ? vw : 0);
        winner_fault.write(found ? fault : 0);
        best_valid_.write(false);
        best_vw_.write(0);
        best_fault_.write(0);
    } else {
        winner_valid.write(false);
        winner_found.write(false);
        winner_vw.write(0);
        winner_fault.write(0);
        if (r) {
            best_valid_.write(true);
            best_vw_.write(vw);
            best_fault_.write(fault);
        }
    }
}

}  // namespace emu
