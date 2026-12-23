// test_exclusion_list.cpp - unit test for ExclusionList.
//
// Reference: a list of (offset, position); excluded_word(q) = OR of the
// one-hots at offset q plus the entry added this cycle if its offset is q
// (bypass).  Checks empty / one / several entries, the bypass, full after
// max_entries adds, step_start and rst clears, and random steps.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/exclusion_list.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

constexpr int DEPTH = 8, DMAX = 12, MAXE = 3;

Bits onehots(const std::vector<int>& positions) {
    Bits b(DMAX);
    for (int p : positions) b[p] = 1;
    return b;
}

struct Harness {
    sc_clock clk;
    sc_signal<bool> rst, step_start, add_valid, full;
    sc_signal<uint32_t> add_offset, add_position, q_offset;
    sc_signal<Bits> excluded_word;
    emu::ExclusionList dut;

    Harness(const char* nm)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          dut(nm, DEPTH, DMAX, MAXE) {
        dut.clk(clk); dut.rst(rst); dut.step_start(step_start);
        dut.add_valid(add_valid); dut.add_offset(add_offset);
        dut.add_position(add_position); dut.q_offset(q_offset);
        dut.excluded_word(excluded_word); dut.full(full);
        add_valid.write(false); step_start.write(false);
        add_offset.write(0); add_position.write(0); q_offset.write(0);
    }
    void settle() { sc_start(SC_ZERO_TIME); sc_start(SC_ZERO_TIME); }
    void edge()   { sc_start(10, SC_NS); }
    void reset()  { rst.write(true); edge(); rst.write(false); }

    Bits query(uint32_t q) { q_offset.write(q); settle(); return excluded_word.read(); }
    void add(uint32_t off, uint32_t pos) {
        add_valid.write(true); add_offset.write(off); add_position.write(pos);
        edge();
        add_valid.write(false);
    }
    void start_step() { step_start.write(true); edge(); step_start.write(false); }
};

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("xl");
    h.reset();

    // --- 1. empty ---
    for (int q = 0; q < DEPTH; ++q)
        chk(h.query(q) == Bits(DMAX), "empty list: offset " + std::to_string(q));
    chk(!h.full.read(), "empty: not full");

    // --- 2. one entry ---
    h.add(2, 5);
    chk(h.query(2) == onehots({5}), "one entry: its offset");
    chk(h.query(3) == Bits(DMAX), "one entry: other offset");
    chk(h.dut.debug_count() == 1, "one entry stored");

    // --- 3. same offset twice, another elsewhere ---
    h.add(2, 0);
    h.add(6, 11);
    chk(h.query(2) == onehots({0, 5}), "two entries on offset 2 OR together");
    chk(h.query(6) == onehots({11}), "entry on offset 6");
    chk(h.query(0) == Bits(DMAX), "offset 0 untouched");
    chk(h.full.read(), "full after max_entries adds");

    // --- 6a. step_start clears ---
    h.start_step();
    chk(h.query(2) == Bits(DMAX) && h.query(6) == Bits(DMAX), "step_start cleared");
    chk(!h.full.read() && h.dut.debug_count() == 0, "step_start: count 0, not full");

    // --- 4. bypass ---
    h.add_valid.write(true); h.add_offset.write(4); h.add_position.write(7);
    chk(h.query(4) == onehots({7}), "bypass: matching q sees the add this cycle");
    chk(h.query(5) == Bits(DMAX), "bypass: other q does not");
    h.edge(); h.add_valid.write(false);
    chk(h.query(4) == onehots({7}), "stored after the edge");
    h.add_valid.write(true); h.add_offset.write(4); h.add_position.write(2);
    chk(h.query(4) == onehots({2, 7}), "bypass ORs with a stored entry on the same offset");
    h.edge(); h.add_valid.write(false);

    // --- 6b. rst clears ---
    h.reset();
    chk(h.query(4) == Bits(DMAX) && h.dut.debug_count() == 0, "rst cleared");

    // --- 7. random, many steps ---
    {
        std::mt19937 rng(20261017);
        for (int step = 0; step < 200; ++step) {
            h.start_step();
            std::vector<std::pair<int, int>> model;
            const int n_adds = rng() % (MAXE + 1);
            for (int a = 0; a < n_adds; ++a) {
                int off = rng() % DEPTH, pos = rng() % DMAX;
                // queries during the add cycle: bypass must agree with the model+add
                h.add_valid.write(true); h.add_offset.write(off); h.add_position.write(pos);
                for (int qn = 0; qn < 3; ++qn) {
                    int q = rng() % DEPTH;
                    std::vector<int> ps;
                    for (auto& e : model) if (e.first == q) ps.push_back(e.second);
                    if (off == q) ps.push_back(pos);
                    chk(h.query(q) == onehots(ps), "random bypass step=" + std::to_string(step));
                }
                h.edge(); h.add_valid.write(false);
                model.push_back({off, pos});
            }
            chk(h.full.read() == (n_adds == MAXE), "random: full flag step=" + std::to_string(step));
            for (int qn = 0; qn < 8; ++qn) {
                int q = rng() % DEPTH;
                std::vector<int> ps;
                for (auto& e : model) if (e.first == q) ps.push_back(e.second);
                chk(h.query(q) == onehots(ps), "random query step=" + std::to_string(step));
            }
        }
    }

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
