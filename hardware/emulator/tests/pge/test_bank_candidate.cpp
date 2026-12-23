// test_bank_candidate.cpp - unit test for BankCandidate.
//
// Synthetic bank in the compiler's layout (each check's faults contiguous at
// base[offset], sorted by (weight, fault)); reference = the same lane in plain
// C++: lowest eligible bit, entry at base + position, vw = sat_add(dp,
// widen(weight)).  Checks directed and random words, the saturation / infinity
// arithmetic, the 2-cycle latency with the marker, reset mid-stream, the dp
// cache (use_cache) and in_valid low.
#include <systemc>

#include <cstdint>
#include <deque>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/bank_candidate.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

Bits word(uint32_t v, int width) {
    Bits b(width);
    for (int i = 0; i < width; ++i) b[i] = (v >> i) & 1;
    return b;
}

// ---- geometry (small widths so saturation is easy to reach) ----
constexpr int DEPTH = 8, DMAX = 12, FID_BITS = 10, W_BITS = 8, VW_BITS = 10;
constexpr uint32_t W_INF = (1u << W_BITS) - 1, VW_INF = (1u << VW_BITS) - 1,
                   VW_MAX = VW_INF - 1;

struct Bank {
    std::vector<int>      degree;      // per offset
    std::vector<uint32_t> base;        // per offset
    std::vector<uint32_t> fault, weight;   // flattened stores
    int entries() const { return int(fault.size()); }

    static Bank random(std::mt19937& rng) {
        Bank b;
        b.degree.resize(DEPTH); b.base.resize(DEPTH);
        for (int o = 0; o < DEPTH; ++o) {
            b.degree[o] = (o == 3) ? 0 : int(rng() % DMAX) + 1;   // one zero-degree check
            b.base[o] = uint32_t(b.fault.size());
            std::vector<std::pair<uint32_t, uint32_t>> row;        // (weight, fault)
            for (int i = 0; i < b.degree[o]; ++i)
                row.push_back({(rng() % 4 == 0) ? W_INF : rng() % 200, rng() % 1000});
            std::sort(row.begin(), row.end());
            for (auto& e : row) { b.weight.push_back(e.first); b.fault.push_back(e.second); }
        }
        return b;
    }
};

struct Exp { bool valid = false; uint32_t vw = 0, fault = 0; bool last = false; };

uint32_t widen(uint32_t w) { return w >= W_INF ? VW_INF : w; }
uint32_t sat_add(uint32_t a, uint32_t b) {
    if (a == VW_INF || b == VW_INF) return VW_INF;
    uint64_t s = uint64_t(a) + b;
    return s > VW_MAX ? VW_MAX : uint32_t(s);
}

Exp reference(const Bank& b, bool valid, int off, uint32_t avail, uint32_t excl,
              uint32_t dp, bool last) {
    Exp e; e.last = last;
    if (!valid) return e;
    uint32_t elig = avail & ~excl & ((1u << DMAX) - 1);
    if (!elig) return e;
    int p = __builtin_ctz(elig);
    uint32_t a = b.base[off] + p;
    e.valid = true;
    e.fault = b.fault[a];
    e.vw = sat_add(dp, widen(b.weight[a]));
    return e;
}

struct Harness {
    sc_clock clk;
    sc_signal<bool> rst, in_valid, in_last, use_cache, cand_valid, out_last;
    sc_signal<uint32_t> in_offset, rd_offset, dp_word, cand_vw, cand_fault;
    sc_signal<Bits> available_word, excluded_word;
    emu::BankCandidate dut;

    Harness(const char* nm, const Bank& b)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          dut(nm, DEPTH, DMAX, b.entries(), FID_BITS, W_BITS, VW_BITS) {
        dut.clk(clk); dut.rst(rst);
        dut.in_valid(in_valid); dut.in_offset(in_offset); dut.in_last(in_last);
        dut.use_cache(use_cache); dut.rd_offset(rd_offset);
        dut.available_word(available_word); dut.dp_word(dp_word);
        dut.excluded_word(excluded_word);
        dut.cand_valid(cand_valid); dut.cand_vw(cand_vw);
        dut.cand_fault(cand_fault); dut.out_last(out_last);
        dut.load_base(b.base);
        dut.load_entries(b.fault, b.weight);
        available_word.write(Bits(DMAX)); excluded_word.write(Bits(DMAX));
        in_valid.write(false); in_last.write(false); use_cache.write(false);
        in_offset.write(0); dp_word.write(0);
    }
    void edge()  { sc_start(10, SC_NS); }
    void reset() { rst.write(true); edge(); rst.write(false); }

    void drive(bool valid, int off, uint32_t avail, uint32_t excl, uint32_t dp,
               bool last, bool cache) {
        in_valid.write(valid); in_offset.write(off);
        available_word.write(word(avail, DMAX)); excluded_word.write(word(excl, DMAX));
        dp_word.write(dp); in_last.write(last); use_cache.write(cache);
    }
    void expect(const Exp& e, const std::string& tag) {
        chk(cand_valid.read() == e.valid, tag + ": cand_valid");
        chk(cand_vw.read() == (e.valid ? e.vw : 0), tag + ": cand_vw");
        chk(cand_fault.read() == (e.valid ? e.fault : 0), tag + ": cand_fault");
        chk(out_last.read() == e.last, tag + ": out_last");
    }
    // One isolated check: drive, two edges, compare, then idle.
    void single(const Bank& b, bool valid, int off, uint32_t avail, uint32_t excl,
                uint32_t dp, bool last, const std::string& tag) {
        drive(valid, off, avail, excl, dp, last, false);
        edge();
        drive(false, 0, 0, 0, 0, false, false);
        edge();
        expect(reference(b, valid, off, avail, excl, dp, last), tag);
        edge();                                        // flush
    }
};

}  // namespace

int sc_main(int, char*[]) {
    std::mt19937 rng(20261016);
    Bank bank = Bank::random(rng);
    Harness h("bc", bank);
    h.reset();
    chk(emu::BankCandidate::latency() == 2, "latency() is 2");

    const uint32_t ALL = (1u << DMAX) - 1;
    auto avail_of = [&](int off) { return uint32_t((1u << bank.degree[off]) - 1); };

    // --- 1. every check, all available, nothing excluded ---
    for (int off = 0; off < DEPTH; ++off)
        h.single(bank, true, off, avail_of(off), 0, 7, false,
                 "all available off=" + std::to_string(off));

    // --- 2. random words per check ---
    for (int t = 0; t < 300; ++t) {
        int off = rng() % DEPTH;
        uint32_t avail = rng() & avail_of(off);
        uint32_t excl  = (t % 7 == 0) ? ALL : (rng() & ALL);        // fully excluded sometimes
        h.single(bank, true, off, avail, excl, rng() % (VW_INF + 1), false,
                 "random t=" + std::to_string(t));
    }

    // --- 3. arithmetic ---
    {
        // find a check whose first entry has a finite weight, and one with inf
        int fin = -1, inf = -1;
        for (int off = 0; off < DEPTH; ++off) {
            if (!bank.degree[off]) continue;
            for (int i = 0; i < bank.degree[off]; ++i) {
                uint32_t w = bank.weight[bank.base[off] + i];
                if (w != W_INF && fin < 0) fin = off * 16 + i;
                if (w == W_INF && inf < 0) inf = off * 16 + i;
            }
        }
        chk(fin >= 0, "test data has a finite weight");
        if (fin >= 0) {
            int off = fin / 16, i = fin % 16;
            uint32_t one = 1u << i;
            h.single(bank, true, off, one, 0, VW_MAX - 1, false, "saturation");      // clamps unless w <= 1
            h.single(bank, true, off, one, 0, VW_INF, false, "dp infinity");
            h.single(bank, true, off, one, 0, 0, false, "widen finite weight");
        }
        if (inf >= 0) {
            int off = inf / 16, i = inf % 16;
            h.single(bank, true, off, 1u << i, 0, 3, false, "weight infinity");
        }
    }

    // --- 7. in_valid low: no candidate ---
    h.single(bank, false, 1, ALL, 0, 5, false, "in_valid low");

    // --- 4 & 5. back-to-back stream with marker, then reset mid-stream ---
    {
        std::deque<Exp> q;                        // expected, 2 behind
        auto run_stream = [&](int n, int reset_at, const std::string& tag) {
            for (int t = 0; t < n + 2; ++t) {
                bool valid = t < n && (rng() % 5 != 0);
                int off = rng() % DEPTH;
                uint32_t avail = rng() & avail_of(off), excl = rng() & ALL,
                         dp = rng() % 300;
                bool last = (t < n) && (t % 6 == 5 || t == reset_at - 1 || t == reset_at);
                h.drive(t < n && valid, off, avail, excl, dp, last, false);
                h.rst.write(t == reset_at);
                h.edge();
                q.push_back(reference(bank, t < n && valid, off, avail, excl, dp, last));
                if (t == reset_at) {                 // wipes in flight + this one
                    for (auto& e : q) e = Exp{};
                }
                if (q.size() > 2) q.pop_front();
                // outputs now show the item driven 2 edges ago = q.front() when size==2
                if (q.size() == 2) {
                    Exp e = q.front();
                    if (t == reset_at) e = Exp{};
                    h.expect(e, tag + " t=" + std::to_string(t));
                }
            }
            h.rst.write(false);
            q.clear();
        };
        run_stream(40, -1, "stream");
        run_stream(40, 17, "reset stream");
    }

    // --- 6. dp cache ---
    {
        h.edge(); h.edge();
        // sweep 1: use_cache 0, real dp = 10 + offset, every check valid
        for (int off = 0; off < DEPTH; ++off) {
            h.drive(true, off, avail_of(off), 0, 10 + off, false, false);
            h.edge();
        }
        h.drive(false, 0, 0, 0, 0, false, false); h.edge(); h.edge();
        for (int off = 0; off < DEPTH; ++off)
            chk(h.dut.debug_cache(off) == uint32_t(10 + off), "cache filled off=" + std::to_string(off));
        // sweep 2: use_cache 1, real dp now garbage; candidates must use 10+off
        for (int off = 0; off < DEPTH; ++off) {
            h.drive(true, off, avail_of(off), 0, 999, false, true);
            h.edge();
            h.drive(false, 0, 0, 0, 0, false, true);
            h.edge();
            h.expect(reference(bank, true, off, avail_of(off), 0, 10 + off, false),
                     "cached dp off=" + std::to_string(off));
            h.edge();
        }
        // use_cache 1 must not write the cache
        chk(h.dut.debug_cache(2) == 12, "cache untouched while use_cache is 1");
        // in_valid low with use_cache 0 must not write either
        h.drive(false, 2, 0, 0, 555, false, false); h.edge();
        chk(h.dut.debug_cache(2) == 12, "cache untouched when in_valid low");
    }

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
