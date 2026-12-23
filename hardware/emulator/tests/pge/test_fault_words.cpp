// test_fault_words.cpp - unit test for FaultWords.
//
// Tables: n_fault words with recognisable content (checks = 3*f+1, positions =
// 5*f+2, info = 7*f+3, masked to width).  Checks: nothing before the first
// request, the words one cycle after a request and held through idle cycles,
// replacement, back-to-back requests, random traffic, reset.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/fault_words.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

constexpr int NF = 20, CB = 14, PB = 9, IB = 6;

Bits word(uint32_t v, int width) {
    Bits b(width);
    for (int i = 0; i < width; ++i) b[i] = (v >> i) & 1;
    return b;
}
uint32_t checks_of(int f)    { return (3 * f + 1) & ((1u << CB) - 1); }
uint32_t positions_of(int f) { return (5 * f + 2) & ((1u << PB) - 1); }
uint32_t info_of(int f)      { return (7 * f + 3) & ((1u << IB) - 1); }

struct Harness {
    sc_clock clk;
    sc_signal<bool> rst, fetch_valid, word_valid;
    sc_signal<uint32_t> fetch_fault, word_fault;
    sc_signal<Bits> word_checks, word_positions, word_info;
    emu::FaultWords dut;

    Harness(const char* nm)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          dut(nm, NF, CB, PB, IB) {
        dut.clk(clk); dut.rst(rst);
        dut.fetch_valid(fetch_valid); dut.fetch_fault(fetch_fault);
        dut.word_valid(word_valid); dut.word_fault(word_fault);
        dut.word_checks(word_checks); dut.word_positions(word_positions);
        dut.word_info(word_info);
        std::vector<Bits> c, p, i;
        for (int f = 0; f < NF; ++f) {
            c.push_back(word(checks_of(f), CB));
            p.push_back(word(positions_of(f), PB));
            i.push_back(word(info_of(f), IB));
        }
        dut.load(c, p, i);
        fetch_valid.write(false); fetch_fault.write(0);
    }
    void settle() { sc_start(SC_ZERO_TIME); sc_start(SC_ZERO_TIME); }
    void edge()   { sc_start(10, SC_NS); }
    void reset()  { rst.write(true); edge(); rst.write(false); settle(); }

    void expect_none(const std::string& tag) {
        chk(!word_valid.read(), tag + ": word_valid low");
        chk(word_fault.read() == 0 && word_checks.read() == Bits(CB) &&
            word_positions.read() == Bits(PB) && word_info.read() == Bits(IB),
            tag + ": words zero");
    }
    void expect(int f, const std::string& tag) {
        chk(word_valid.read(), tag + ": word_valid");
        chk(word_fault.read() == uint32_t(f), tag + ": word_fault");
        chk(word_checks.read() == word(checks_of(f), CB), tag + ": word_checks");
        chk(word_positions.read() == word(positions_of(f), PB), tag + ": word_positions");
        chk(word_info.read() == word(info_of(f), IB), tag + ": word_info");
    }
    void request(int f) { fetch_valid.write(true); fetch_fault.write(f); }
    // idle drives a garbage fault id: word_fault must come from the remembered request
    void idle()         { fetch_valid.write(false); fetch_fault.write(NF + 7); }
};

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("fw");
    h.reset();

    // --- 1. nothing yet ---
    h.expect_none("after reset");

    // --- 2. one request, then hold ---
    h.request(4); h.settle();
    h.expect_none("request cycle: still nothing");
    h.edge(); h.idle(); h.settle();
    h.expect(4, "cycle after request: live");
    for (int k = 0; k < 5; ++k) { h.edge(); h.settle(); h.expect(4, "held k=" + std::to_string(k)); }

    // --- 3. replacement ---
    h.request(11); h.settle();
    h.expect(4, "request cycle still presents the old words");
    h.edge(); h.idle(); h.settle();
    h.expect(11, "replaced");
    h.edge(); h.settle(); h.expect(11, "replaced and held");

    // --- 4. back to back ---
    for (int f = 0; f < 6; ++f) {
        h.request(f); h.settle();
        if (f > 0) h.expect(f - 1, "b2b presents previous f=" + std::to_string(f - 1));
        h.edge();
    }
    h.idle(); h.settle(); h.expect(5, "b2b last");

    // --- 5. random ---
    {
        std::mt19937 rng(20261019);
        int held = 5, pending = -1;
        for (int t = 0; t < 400; ++t) {
            const bool req = (rng() % 3) != 0;
            const int f = rng() % NF;
            if (req) h.request(f); else h.idle();
            h.settle();
            if (pending >= 0) held = pending;            // last cycle's request is live now
            h.expect(held, "random t=" + std::to_string(t));
            h.edge();
            pending = req ? f : -1;
        }
    }

    // --- 6. reset, then a request ---
    h.idle(); h.reset();
    h.expect_none("after second reset");
    h.request(17); h.edge(); h.idle(); h.settle();
    h.expect(17, "request after reset");

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
