// test_reset_walker.cpp - unit test for ResetWalker.
//
// Reference: a walk writes offset c in cycle c (c = 0..depth-1) with wr_valid
// and busy high, done in cycle depth-1, then idle; it begins with a start pulse
// or with a reset (no start).  Depths 1, 6 and 16: the walk after reset, a
// started walk, back to back, one idle cycle between, reset mid-walk.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <string>

#include "pge/reset_walker.hpp"

using namespace sc_core;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

struct Harness {
    sc_clock clk;
    sc_signal<bool> rst, start, wr_valid, busy, done;
    sc_signal<uint32_t> wr_offset;
    emu::ResetWalker dut;
    const int depth;

    Harness(const char* nm, int d)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          dut(nm, d), depth(d) {
        dut.clk(clk); dut.rst(rst); dut.start(start);
        dut.wr_valid(wr_valid); dut.wr_offset(wr_offset);
        dut.busy(busy); dut.done(done);
        start.write(false);
    }
    void settle() { sc_start(SC_ZERO_TIME); sc_start(SC_ZERO_TIME); }
    void edge()   { sc_start(10, SC_NS); }
    void reset()  { rst.write(true); edge(); rst.write(false); }

    void check_idle(const std::string& t) {
        settle();
        chk(!wr_valid.read() && !busy.read() && !done.read() && wr_offset.read() == 0,
            t + ": idle");
    }

    // One walk, every cycle checked; returns its cycle count.  started = drive a
    // start pulse in cycle 0; reset_at >= 0 = reset sampled at that cycle's edge.
    int walk(const std::string& tag, int reset_at = -1, bool started = true) {
        int cycles = 0;
        for (int c = 0; c < depth; ++c) {
            start.write(started && c == 0);
            rst.write(c == reset_at);
            settle();
            const std::string t = tag + " c=" + std::to_string(c);
            chk(wr_valid.read(), t + ": wr_valid");
            chk(wr_offset.read() == uint32_t(c), t + ": wr_offset");
            chk(busy.read(), t + ": busy");
            chk(done.read() == (c == depth - 1), t + ": done");
            edge();
            ++cycles;
            if (c == reset_at) {
                start.write(false); rst.write(false);
                return cycles;
            }
        }
        start.write(false);
        check_idle(tag + " after done");
        return cycles;
    }
};

void run_depth(Harness& h) {
    const int d = h.depth;
    const std::string nm = "rw" + std::to_string(d);

    // --- 0. the walk after reset, no start ---
    h.reset();
    chk(h.walk(nm + " after reset", -1, /*started=*/false) == d,
        nm + ": reset walk takes depth cycles");

    // --- 1. one started walk ---
    chk(h.walk(nm + " first") == d, nm + ": walk takes depth cycles");

    // --- 2. back to back: start the cycle after done ---
    chk(h.walk(nm + " second") == d, nm + ": second walk takes depth cycles");
    chk(h.walk(nm + " third") == d, nm + ": third walk takes depth cycles");

    // --- 3. one idle cycle between walks ---
    h.edge();
    h.check_idle(nm + " idle gap");
    chk(h.walk(nm + " after gap") == d, nm + ": walk after a gap");

    // --- 4. reset mid-walk: fresh walk from 0, then a clean started walk ---
    if (d > 1) {
        chk(h.walk(nm + " interrupted", /*reset_at=*/d / 2) == d / 2 + 1,
            nm + ": interrupted walk stops at the reset");
        chk(h.walk(nm + " restarted by reset", -1, /*started=*/false) == d,
            nm + ": walk after the reset edge runs from 0 without a start");
        chk(h.walk(nm + " after interrupt") == d, nm + ": started walk after reset runs clean");
    }
}

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    // all harnesses exist before the first sc_start
    Harness h1("rw1", 1), h6("rw6", 6), h16("rw16", 16);
    run_depth(h1);
    run_depth(h6);
    run_depth(h16);
    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
