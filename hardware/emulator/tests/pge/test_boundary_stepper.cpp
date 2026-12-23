// test_boundary_stepper.cpp - unit test for BoundaryStepper.
//
// Reference: per bank, the ascending offsets set in the mask; cycle c (0 = the
// sweep_start cycle) issues the c-th offset of every bank that has one,
// last_issue when the longest bank finishes, busy from start through that
// cycle.  Checks empty / single / one long bank, 200 random sweeps back to
// back, and reset mid-sweep.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/boundary_stepper.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

constexpr int B = 8, D = 6, W = B * D;

Bits mask_from(const std::vector<int>& idx) {
    Bits m(W);
    for (int i : idx) m[i] = 1;
    return m;
}

// per-bank ascending offsets
std::vector<std::vector<int>> per_bank(const Bits& m) {
    std::vector<std::vector<int>> r(B);
    for (int o = 0; o < D; ++o)
        for (int b = 0; b < B; ++b)
            if (m[o * B + b]) r[b].push_back(o);
    return r;
}

struct Harness {
    sc_clock clk;
    sc_signal<bool> rst, sweep_start, last_issue, busy;
    sc_signal<Bits> boundary_mask, issue_valid;
    sc_vector<sc_signal<uint32_t>> issue_offset;
    emu::BoundaryStepper dut;

    Harness(const char* nm)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          issue_offset((std::string(nm) + "_off").c_str(), B),
          dut(nm, B, D) {
        dut.clk(clk); dut.rst(rst); dut.sweep_start(sweep_start);
        dut.boundary_mask(boundary_mask); dut.issue_valid(issue_valid);
        for (int b = 0; b < B; ++b) dut.issue_offset[b](issue_offset[b]);
        dut.last_issue(last_issue); dut.busy(busy);
        sweep_start.write(false); boundary_mask.write(Bits(W));
    }
    void settle() { sc_start(SC_ZERO_TIME); sc_start(SC_ZERO_TIME); }
    void edge()   { sc_start(10, SC_NS); }
    void reset()  { rst.write(true); edge(); rst.write(false); }

    // Run one whole sweep from sweep_start, checking every cycle; returns the
    // number of cycles it took (>= 1).
    int sweep(const Bits& m, const std::string& tag, int reset_at = -1) {
        auto ref = per_bank(m);
        int len = 0;
        for (auto& v : ref) len = std::max(len, int(v.size()));
        if (len == 0) len = 1;                       // empty: one marker cycle
        int cycles = 0;
        for (int c = 0; ; ++c) {
            sweep_start.write(c == 0);
            boundary_mask.write(c == 0 ? m : Bits(W));
            rst.write(c == reset_at);
            settle();
            const std::string t = tag + " c=" + std::to_string(c);
            if (reset_at >= 0 && c >= reset_at) {
                // reset sampled at this edge: outputs still reflect the walk
                // this cycle; after the edge everything is idle
                edge();
                settle();
                chk(!busy.read() && !last_issue.read() && !issue_valid.read().any(),
                    t + ": idle after reset");
                sweep_start.write(false); rst.write(false);
                return c + 1;
            }
            const Bits& v = issue_valid.read();
            for (int b = 0; b < B; ++b) {
                const bool exp_v = c < int(ref[b].size());
                chk((v[b] != 0) == exp_v, t + ": issue_valid bank " + std::to_string(b));
                if (exp_v) chk(issue_offset[b].read() == uint32_t(ref[b][c]),
                               t + ": issue_offset bank " + std::to_string(b));
                else chk(issue_offset[b].read() == 0, t + ": idle bank offset 0");
            }
            chk(busy.read(), t + ": busy during the sweep");
            chk(last_issue.read() == (c == len - 1), t + ": last_issue");
            edge();
            ++cycles;
            if (c == len - 1) break;
        }
        sweep_start.write(false);
        settle();
        chk(!busy.read() && !last_issue.read() && !issue_valid.read().any(),
            tag + ": idle after last_issue");
        return cycles;
    }
};

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("bs");
    h.reset();

    // --- 1. empty ---
    chk(h.sweep(Bits(W), "empty") == 1, "empty boundary takes one cycle");

    // --- 2. single check: bank 3 offset 4 ---
    chk(h.sweep(mask_from({4 * B + 3}), "single") == 1, "single check takes one cycle");

    // --- 3. one long bank ---
    {
        std::vector<int> idx;
        for (int o = 0; o < D; ++o) idx.push_back(o * B + 5);   // bank 5: every offset
        idx.push_back(0 * B + 1); idx.push_back(2 * B + 7);     // banks 1 and 7: one each
        chk(h.sweep(mask_from(idx), "long bank") == D, "long bank sets the length");
    }

    // --- 4. random back to back ---
    {
        std::mt19937 rng(20261017);
        for (int s = 0; s < 200; ++s) {
            std::vector<int> idx;
            const int density = 1 + rng() % 4;                   // 1..4 of 8 bits per 8
            for (int i = 0; i < W; ++i) if (int(rng() % 8) < density) idx.push_back(i);
            h.sweep(mask_from(idx), "random s=" + std::to_string(s));
        }
    }

    // --- 5. reset mid-sweep, then a clean sweep ---
    {
        std::vector<int> idx;
        for (int o = 0; o < D; ++o) idx.push_back(o * B + 2);
        h.sweep(mask_from(idx), "reset sweep", /*reset_at=*/2);
        chk(h.sweep(mask_from({1 * B + 0, 3 * B + 0, 0 * B + 6}), "after reset") == 2,
            "sweep after reset runs clean");
    }

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
