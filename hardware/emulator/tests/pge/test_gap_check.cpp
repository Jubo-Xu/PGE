// test_gap_check.cpp - unit test for GapCheck.
//
// Cases: n_logical 0 -> reject 0; 1, 2, 7, 0xffff, 0xffffffff -> reject 1;
// back to 0 -> reject 0 (no stickiness: the module holds no state).
#include <systemc>

#include <cstdint>
#include <iostream>
#include <string>

#include "pge/gap_check.hpp"

using namespace sc_core;

namespace {
bool all_passed = true;
int  n_checks = 0;
void chk(bool c, const std::string& what) {
    ++n_checks;
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}
}  // namespace

int sc_main(int, char**) {
    sc_signal<uint32_t> n_logical{"n_logical"};
    sc_signal<bool>     reject{"reject"};
    emu::GapCheck dut("dut");
    dut.n_logical(n_logical);
    dut.reject(reject);

    // one delta for the input to reach the method, one for its output write
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    auto settle = [] {
        do { sc_start(SC_ZERO_TIME); } while (sc_pending_activity_at_current_time());
    };

    const uint32_t seq[] = {0, 1, 0, 2, 7, 0xffffu, 0xffffffffu, 0};
    for (uint32_t v : seq) {
        n_logical.write(v);
        settle();
        chk(reject.read() == (v != 0), "n_logical " + std::to_string(v));
    }

    std::cout << (all_passed ? "PASS" : "FAIL") << " (" << n_checks << " checks)\n";
    return all_passed ? 0 : 1;
}
