// test_running_min.cpp - unit test for RunningMin.
//
// Reference: per sweep, the minimum by (vw, fault) over the valid candidates;
// fetch pulses exactly when the running minimum changes.  Directed cases
// (single, decreasing / increasing, tie, winner in the marker cycle, empty
// sweep, one-cycle winner pulse), random back-to-back sweeps, reset mid-sweep.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/running_min.hpp"

using namespace sc_core;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

struct Harness {
    sc_clock clk;
    sc_signal<bool> rst, cand_valid, in_last, fetch_valid, winner_valid, winner_found;
    sc_signal<uint32_t> cand_vw, cand_fault, fetch_fault, winner_vw, winner_fault;
    emu::RunningMin dut;

    Harness(const char* nm)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          dut(nm) {
        dut.clk(clk); dut.rst(rst);
        dut.cand_valid(cand_valid); dut.cand_vw(cand_vw); dut.cand_fault(cand_fault);
        dut.in_last(in_last);
        dut.fetch_valid(fetch_valid); dut.fetch_fault(fetch_fault);
        dut.winner_valid(winner_valid); dut.winner_found(winner_found);
        dut.winner_vw(winner_vw); dut.winner_fault(winner_fault);
        cand_valid.write(false); in_last.write(false);
        cand_vw.write(0); cand_fault.write(0);
    }
    void settle() { sc_start(SC_ZERO_TIME); sc_start(SC_ZERO_TIME); }
    void edge()   { sc_start(10, SC_NS); }
    void reset()  { rst.write(true); edge(); rst.write(false); }

    // one cycle: fetch checked before the edge, the winner outputs after it
    void cycle(bool v, uint32_t vw, uint32_t f, bool last, bool exp_fetch,
               bool exp_wv, bool exp_found, uint32_t exp_vw, uint32_t exp_f,
               const std::string& tag) {
        cand_valid.write(v); cand_vw.write(vw); cand_fault.write(f); in_last.write(last);
        settle();
        chk(fetch_valid.read() == exp_fetch, tag + ": fetch_valid");
        chk(fetch_fault.read() == (exp_fetch ? f : 0), tag + ": fetch_fault");
        edge();
        chk(winner_valid.read() == exp_wv, tag + ": winner_valid");
        chk(winner_found.read() == (exp_wv && exp_found), tag + ": winner_found");
        chk(winner_vw.read() == ((exp_wv && exp_found) ? exp_vw : 0), tag + ": winner_vw");
        chk(winner_fault.read() == ((exp_wv && exp_found) ? exp_f : 0), tag + ": winner_fault");
    }
};

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("rm");
    h.reset();

    // --- 1. one candidate, then the marker ---
    h.cycle(true, 50, 7, false, true,  false, false, 0, 0, "single cand");
    h.cycle(false, 0, 0, true,  false, true,  true, 50, 7, "single marker");
    h.cycle(false, 0, 0, false, false, false, false, 0, 0, "after: idle");

    // --- 2. decreasing then increasing ---
    h.cycle(true, 90, 1, false, true,  false, false, 0, 0, "dec 90");
    h.cycle(true, 60, 2, false, true,  false, false, 0, 0, "dec 60");
    h.cycle(true, 70, 3, false, false, false, false, 0, 0, "inc 70 no fetch");
    h.cycle(true, 60, 9, false, false, false, false, 0, 0, "equal vw larger id no fetch");
    h.cycle(true, 10, 4, false, true,  false, false, 0, 0, "dec 10");
    h.cycle(false, 0, 0, true,  false, true,  true, 10, 4, "marker -> 10/4");

    // --- 3. tie on vw: smaller id replaces ---
    h.cycle(true, 33, 500, false, true,  false, false, 0, 0, "tie first");
    h.cycle(true, 33, 20,  false, true,  false, false, 0, 0, "tie smaller id replaces");
    h.cycle(true, 33, 21,  false, false, false, false, 0, 0, "tie larger id does not");
    h.cycle(false, 0, 0,   true,  false, true,  true, 33, 20, "tie marker");

    // --- 4. winner arrives in the marker cycle ---
    h.cycle(true, 40, 8, false, true,  false, false, 0, 0, "pre");
    h.cycle(true, 5,  9, true,  true,  true,  true, 5, 9, "winner in marker cycle: fetch + winner");

    // --- 5. empty sweep ---
    h.cycle(false, 0, 0, true, false, true, false, 0, 0, "empty sweep");
    // an invalid candidate carrying a small pair never counts
    h.cycle(false, 1, 1, true, false, true, false, 0, 0, "invalid cand ignored");

    // --- 6. pulse: nothing without a marker ---
    h.cycle(true, 3, 3, false, true, false, false, 0, 0, "cand no marker");
    h.cycle(false, 0, 0, false, false, false, false, 0, 0, "still no marker");
    h.cycle(false, 0, 0, true, false, true, true, 3, 3, "marker later");

    // --- 7. random back-to-back sweeps ---
    {
        std::mt19937 rng(20261018);
        for (int s = 0; s < 300; ++s) {
            const int n = rng() % 6;                       // candidates before the marker cycle
            bool bv = false; uint32_t bw = 0, bf = 0;
            for (int t = 0; t <= n; ++t) {
                const bool last = (t == n);
                const bool v = (rng() % 4) != 0;
                const uint32_t vw = (s % 3 == 0) ? rng() % 3 : rng() % 1000;
                const uint32_t f  = rng() % 64;
                const bool rep = v && (!bv || vw < bw || (vw == bw && f < bf));
                if (rep) { bv = true; bw = vw; bf = f; }
                h.cycle(v, vw, f, last, rep, last, bv, bw, bf,
                        "random s=" + std::to_string(s) + " t=" + std::to_string(t));
            }
        }
    }

    // --- 8. reset mid-sweep ---
    h.cycle(true, 2, 2, false, true, false, false, 0, 0, "before reset");
    h.reset();
    h.cycle(true, 9, 9, false, true,  false, false, 0, 0, "after reset: 9 is new best");
    h.cycle(false, 0, 0, true, false, true,  true, 9, 9, "after reset: winner 9, not 2");

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
