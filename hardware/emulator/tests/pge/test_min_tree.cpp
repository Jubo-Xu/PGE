// test_min_tree.cpp - unit test for MinTree.
//
// Reference: the minimum over valid inputs by (vw, fault), smaller fault id on
// a tie.  For every stage count 0..levels: directed cases (none / one valid,
// tie, invalid input never wins), random sets checked latency() cycles later;
// for the pipelined trees a stream with a new set every cycle, the marker
// travelling with its set, and a reset mid-stream.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "pge/min_tree.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;

void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

struct Ref { bool valid = false; uint32_t vw = 0, fault = 0; };

Ref reference(const std::vector<int>& valid, const std::vector<uint32_t>& vw,
              const std::vector<uint32_t>& fault) {
    Ref r;
    for (std::size_t b = 0; b < valid.size(); ++b) {
        if (!valid[b]) continue;
        if (!r.valid || vw[b] < r.vw || (vw[b] == r.vw && fault[b] < r.fault))
            r = {true, vw[b], fault[b]};
    }
    return r;
}

struct Harness {
    const int B;
    sc_clock clk;
    sc_signal<bool> rst, in_last;
    sc_signal<Bits> valid;
    sc_vector<sc_signal<uint32_t>> vw, fault;
    sc_signal<bool> min_valid, out_last;
    sc_signal<uint32_t> min_vw, min_fault;
    emu::MinTree dut;

    Harness(const char* nm, int banks, int stages)
        : B(banks),
          clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          vw((std::string(nm) + "_vw").c_str(), banks),
          fault((std::string(nm) + "_fault").c_str(), banks),
          dut(nm, banks, stages) {
        dut.clk(clk); dut.rst(rst);
        dut.cand_valid(valid); dut.in_last(in_last);
        for (int b = 0; b < B; ++b) { dut.cand_vw[b](vw[b]); dut.cand_fault[b](fault[b]); }
        dut.min_valid(min_valid); dut.min_vw(min_vw);
        dut.min_fault(min_fault); dut.out_last(out_last);
        valid.write(Bits(B));
    }

    // reset() is called after all harnesses exist (no signals after sc_start)
    void advance() { sc_start(10, SC_NS); }        // exactly one posedge
    void reset() { rst.write(true); advance(); rst.write(false); }

    void set(const std::vector<int>& v, const std::vector<uint32_t>& w,
             const std::vector<uint32_t>& f, bool last = false) {
        Bits vb(B);
        for (int b = 0; b < B; ++b) { vb[b] = v[b] ? 1 : 0; vw[b].write(w[b]); fault[b].write(f[b]); }
        valid.write(vb);
        in_last.write(last);
    }

    // Apply inputs, then advance exactly latency() edges.
    void apply(const std::vector<int>& v, const std::vector<uint32_t>& w,
               const std::vector<uint32_t>& f, bool last = false) {
        set(v, w, f, last);
        if (dut.latency() == 0) sc_start(1, SC_NS);              // combinational settle
        for (int i = 0; i < dut.latency(); ++i) advance();       // one edge per stage
    }

    void expect(const Ref& r, bool last, const std::string& tag) {
        chk(min_valid.read() == r.valid, tag + ": min_valid");
        chk(min_vw.read() == (r.valid ? r.vw : 0), tag + ": min_vw");
        chk(min_fault.read() == (r.valid ? r.fault : 0), tag + ": min_fault");
        chk(out_last.read() == last, tag + ": out_last");
    }
};

}  // namespace

int sc_main(int, char*[]) {
    const int B = 16;
    int levels = 0; while ((1 << levels) < B) ++levels;

    // Every DUT is built before the first sc_start (elaboration happens once).
    std::vector<std::unique_ptr<Harness>> dir, rnd, str;
    for (int stages = 0; stages <= levels; ++stages) {
        dir.emplace_back(new Harness(("dir" + std::to_string(stages)).c_str(), B, stages));
        rnd.emplace_back(new Harness(("rnd" + std::to_string(stages)).c_str(), B, stages));
        if (stages > 0)
            str.emplace_back(new Harness(("str" + std::to_string(stages)).c_str(), B, stages));
    }
    for (auto& h : dir) h->reset();
    for (auto& h : rnd) h->reset();
    for (auto& h : str) h->reset();

    // --- 1..4: directed, every stage count (the tie-break must survive pipelining) ---
    for (int stages = 0; stages <= levels; ++stages) {
        Harness& h = *dir[stages];
        const std::string s = " stages=" + std::to_string(stages);
        std::vector<int> v(B, 0);
        std::vector<uint32_t> w(B, 0), f(B, 0);

        h.apply(v, w, f);
        h.expect(Ref{}, false, "no valid input" + s);

        v.assign(B, 0); v[7] = 1; w[7] = 65535; f[7] = 4000;
        h.apply(v, w, f);
        h.expect(Ref{true, 65535, 4000}, false, "single valid input wins" + s);

        // tie on vw across banks 2, 9, 13: fault ids 300, 17, 1200 -> 17
        v.assign(B, 0); w.assign(B, 0); f.assign(B, 0);
        v[2] = v[9] = v[13] = 1; w[2] = w[9] = w[13] = 42;
        f[2] = 300; f[9] = 17; f[13] = 1200;
        h.apply(v, w, f);
        h.expect(Ref{true, 42, 17}, false, "tie on vw -> smaller fault id" + s);

        // an invalid input carrying the smallest pair must not win
        v[0] = 0; w[0] = 1; f[0] = 0;
        h.apply(v, w, f);
        h.expect(Ref{true, 42, 17}, false, "invalid input never wins" + s);

        // distinct vw: the smallest vw wins regardless of fault id order
        v.assign(B, 1);
        for (int b = 0; b < B; ++b) { w[b] = 1000 - 10 * b; f[b] = b; }
        h.apply(v, w, f);
        h.expect(Ref{true, 1000 - 10 * (B - 1), B - 1}, false, "smallest vw wins" + s);
    }

    // --- 5: randomised, every stage count ---
    {
        std::mt19937 rng(20261015);
        for (int stages = 0; stages <= levels; ++stages) {
            Harness& h = *rnd[stages];
            chk(h.dut.latency() == stages, "latency() reports the stage count");
            for (int trial = 0; trial < 300; ++trial) {
                std::vector<int> v(B);
                std::vector<uint32_t> w(B), f(B);
                for (int b = 0; b < B; ++b) {
                    v[b] = (rng() % 4) != 0;
                    w[b] = (trial % 3 == 0) ? (rng() % 4) : (rng() % 65536);   // ties often
                    f[b] = rng() % 4096;
                }
                const bool last = (trial % 5 == 0);
                h.apply(v, w, f, last);
                h.expect(reference(v, w, f), last,
                         "random stages=" + std::to_string(stages) +
                         " trial=" + std::to_string(trial));
            }
        }
    }

    // --- 6, 7, 8: streaming with reset and marker, pipelined ---
    for (int stages = 1; stages <= levels; ++stages) {
        Harness& h = *str[stages - 1];
        const int L = h.dut.latency();
        const std::string s = " stages=" + std::to_string(stages);
        std::mt19937 rng(7 + stages);
        const int N = 24, RESET_AT = 12;             // reset asserted during cycle 12
        std::vector<Ref> exp(N);
        std::vector<bool> lastv(N);
        std::vector<std::vector<int>> vs(N); std::vector<std::vector<uint32_t>> ws(N), fs(N);
        for (int t = 0; t < N; ++t) {
            vs[t].resize(B); ws[t].resize(B); fs[t].resize(B);
            for (int b = 0; b < B; ++b) { vs[t][b] = 1; ws[t][b] = rng() % 100; fs[t][b] = rng() % 50; }
            exp[t] = reference(vs[t], ws[t], fs[t]);
            lastv[t] = (t == 5 || t == 11 || t == 12 || t == 20);   // markers IN FLIGHT at the reset edge
        }
        // set t is captured at edge t and shows at the output after edge t+L-1;
        // the reset at edge RESET_AT clears every stage and drops that cycle's set
        for (int t = 0; t < N + L - 1; ++t) {
            if (t < N) h.set(vs[t], ws[t], fs[t], lastv[t]);
            h.rst.write(t == RESET_AT);
            h.advance();
            const int src = t - L + 1;
            if (src < 0) continue;
            const bool cleared = (t >= RESET_AT && t <= RESET_AT + L - 1);
            if (cleared) h.expect(Ref{}, false, "cleared by reset t=" + std::to_string(t) + s);
            else         h.expect(exp[src], lastv[src], "stream t=" + std::to_string(t) + s);
        }
    }

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
