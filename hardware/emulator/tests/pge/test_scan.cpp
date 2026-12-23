// test_scan.cpp - the whole scan against the reference selection on real
// compiler tables.
//
// Usage: test_scan <table set dir>  (manifest.json + mem/).  Reference: a C++
// port of hardware/verification/pge/ref_scan.py (equal to the golden model's
// _select_candidates, see test_ref_scan.py) over the same per-bank files.  The
// available and dp tables are asynchronous mocks changed during a step as the
// grow top would (bits cleared after each winner, dp garbage after the first);
// the winners must still match the start-of-step snapshot.  Checks the 3-cycle
// winner timing, the empty boundary, 300 random steps, and reset mid-step.
#include <systemc>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "lib/memfile.hpp"
#include "nlohmann/json.hpp"
#include "pge/scan.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;
using nlohmann::json;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

uint32_t to_u32(const Bits& b, int lo = 0, int n = 32) {
    uint32_t v = 0;
    for (int i = 0; i < n && lo + i < int(b.size()); ++i) if (b[lo + i]) v |= (1u << i);
    return v;
}
Bits from_u32(uint32_t v, int width) {
    Bits b(width);
    for (int i = 0; i < width && i < 32; ++i) b[i] = (v >> i) & 1;
    return b;
}
std::string two(int b) { return (b < 10 ? "0" : "") + std::to_string(b); }

// ---------------------------------------------------------------- tables --
struct Tables {
    int banks, depth, width, bank_bits, n_fault, dmax, entries, fid_bits, weight_bits,
        vw_bits, m, slots, index_bits, pos_bits, info_bits;
    std::string fmt, dir;
    std::vector<std::vector<uint32_t>> base, fid, wgt;      // [bank][...]
    std::vector<Bits> avail_img;                            // [pi]
    Bits has_avail_img;                                     // [width]
    std::vector<std::vector<int>> checks, positions;        // [fault][slot]

    uint32_t w_inf() const { return (1u << weight_bits) - 1; }
    uint32_t vw_inf() const { return (1u << vw_bits) - 1; }
    uint32_t widen(uint32_t w) const { return w >= w_inf() ? vw_inf() : w; }
    uint32_t sat_add(uint32_t a, uint32_t b) const {
        if (a == vw_inf() || b == vw_inf()) return vw_inf();
        uint64_t s = uint64_t(a) + b;
        return s > vw_inf() - 1 ? vw_inf() - 1 : uint32_t(s);
    }
    int bank_of(int pi) const { return pi & (banks - 1); }
    int off_of(int pi) const { return pi >> bank_bits; }

    static Tables load(const std::string& dir) {
        Tables t; t.dir = dir;
        std::ifstream mf(dir + "/manifest.json");
        if (!mf) throw std::runtime_error("cannot open " + dir + "/manifest.json");
        json man; mf >> man;
        const auto& part = man.at("partition");
        const auto& mem = man.at("memories");
        t.banks = part.at("banks"); t.depth = part.at("max_depth"); t.width = part.at("width");
        t.bank_bits = 0; while ((1 << t.bank_bits) < t.banks) ++t.bank_bits;
        t.n_fault = man.at("circuit_stats").at("n_fault");
        t.fmt = man.at("mem_format");
        const auto& st = mem.at("fault_id_store").at("entry");
        t.entries = st.at("max_depth"); t.fid_bits = st.at("fault_id_bits");
        t.weight_bits = st.at("weight_bits");
        t.vw_bits = man.at("engine").at("quant").at("vw_bits");
        t.m = man.at("engine").at("max_bits_per_step");
        const auto& f2c = mem.at("fault_to_checks").at("entry");
        t.slots = f2c.at("slots"); t.index_bits = f2c.at("index_bits");
        t.pos_bits = mem.at("fault_positions").at("entry").at("slot_bits");
        t.info_bits = mem.at("fault_info").at("word_bits");
        t.dmax = mem.at("available").at("word_bits");
        const int base_bits = mem.at("base").at("word_bits");

        t.base.resize(t.banks); t.fid.resize(t.banks); t.wgt.resize(t.banks);
        std::vector<std::vector<Bits>> avail_b(t.banks);
        for (int b = 0; b < t.banks; ++b) {
            auto rd = [&](const std::string& name, int w) {
                return emu::load_mem(dir + "/mem/" + name + "/" + name + "_bank" + two(b) + ".mem", w, t.fmt);
            };
            for (const Bits& x : rd("base", base_bits)) t.base[b].push_back(to_u32(x));
            for (const Bits& x : rd("fault_id_store", t.fid_bits)) t.fid[b].push_back(to_u32(x));
            for (const Bits& x : rd("weight_store", t.weight_bits)) t.wgt[b].push_back(to_u32(x));
            avail_b[b] = rd("available", t.dmax);
        }
        t.avail_img.resize(t.width);
        for (int pi = 0; pi < t.width; ++pi) t.avail_img[pi] = avail_b[t.bank_of(pi)][t.off_of(pi)];
        t.has_avail_img = emu::load_mem(dir + "/mem/has_available/has_available.mem", t.width, t.fmt).at(0);

        auto f2cw = emu::load_mem(dir + "/mem/fault_to_checks.mem", t.slots * (1 + t.index_bits), t.fmt);
        auto posw = emu::load_mem(dir + "/mem/fault_positions/fault_positions.mem", t.slots * t.pos_bits, t.fmt);
        t.checks.resize(t.n_fault); t.positions.resize(t.n_fault);
        for (int f = 0; f < t.n_fault; ++f)
            for (int i = 0; i < t.slots; ++i) {
                const int lo = i * (1 + t.index_bits);
                if (!f2cw[f][lo]) continue;
                t.checks[f].push_back(int(to_u32(f2cw[f], lo + 1, t.index_bits)));
                t.positions[f].push_back(int(to_u32(posw[f], i * t.pos_bits, t.pos_bits)));
            }
        return t;
    }
};

// ------------------------------------------------------------- reference --
struct Winner { uint32_t vw, fault; };

// one sweep over `boundary`, excluding positions in `excl`
bool ref_sweep(const Tables& t, const Bits& boundary, const std::vector<uint32_t>& dp,
               const std::vector<Bits>& avail, const std::vector<Bits>& excl, Winner& out) {
    bool found = false;
    for (int pi = 0; pi < t.width; ++pi) {
        if (!boundary[pi]) continue;
        int p = -1;
        for (int i = 0; i < t.dmax; ++i)
            if (avail[pi][i] && !excl[pi][i]) { p = i; break; }
        if (p < 0) continue;
        const int b = t.bank_of(pi), a = t.base[b][t.off_of(pi)] + p;
        const uint32_t fault = t.fid[b][a];
        const uint32_t vw = t.sat_add(dp[pi], t.widen(t.wgt[b][a]));
        if (!found || vw < out.vw || (vw == out.vw && fault < out.fault)) {
            out = {vw, fault}; found = true;
        }
    }
    return found;
}

std::vector<Winner> ref_scan(const Tables& t, const Bits& cluster, const Bits& has_avail,
                             const std::vector<uint32_t>& dp, const std::vector<Bits>& avail) {
    Bits boundary(t.width);
    for (int i = 0; i < t.width; ++i) boundary[i] = cluster[i] & has_avail[i];
    std::vector<Bits> excl(t.width, Bits(t.dmax));
    std::vector<Winner> ws;
    for (int k = 0; k < t.m; ++k) {
        Winner w;
        if (!ref_sweep(t, boundary, dp, avail, excl, w)) break;
        ws.push_back(w);
        for (std::size_t i = 0; i < t.checks[w.fault].size(); ++i)
            excl[t.checks[w.fault][i]][t.positions[w.fault][i]] = 1;
    }
    return ws;
}

// ------------------------------------------------- external table mocks --
// asynchronous per-bank arrays; the test writes right after an edge, where a
// RegFileRAM write would have landed
SC_MODULE(AvailMock) {
    sc_in<uint32_t> addr; sc_out<Bits> data;
    std::vector<Bits> mem; sc_signal<bool> bump;
    AvailMock(sc_module_name nm, int depth, int width) : sc_module(nm), mem(depth, Bits(width)) {
        SC_METHOD(read); sensitive << addr << bump;
    }
    void read() { uint32_t a = addr.read(); data.write(a < mem.size() ? mem[a] : Bits(mem[0].size())); }
    void set(uint32_t a, const Bits& v) { mem[a] = v; bump.write(!bump.read()); }
};
SC_MODULE(DpMock) {
    sc_in<uint32_t> addr; sc_out<uint32_t> data;
    std::vector<uint32_t> mem; sc_signal<bool> bump;
    DpMock(sc_module_name nm, int depth) : sc_module(nm), mem(depth, 0) {
        SC_METHOD(read); sensitive << addr << bump;
    }
    void read() { uint32_t a = addr.read(); data.write(a < mem.size() ? mem[a] : 0); }
    void set(uint32_t a, uint32_t v) { mem[a] = v; bump.write(!bump.read()); }
};

// ---------------------------------------------------------------- harness --
struct Harness {
    const Tables& t;
    sc_clock clk;
    sc_signal<bool> rst, step_start, winner_valid, winner_found, step_done, busy;
    sc_signal<Bits> cluster_checks, has_available, winner_checks, winner_positions, winner_info;
    sc_signal<uint32_t> winner_fault, winner_vw;
    sc_vector<sc_signal<uint32_t>> rd_offset, dp_word;
    sc_vector<sc_signal<Bits>> available_word;
    sc_vector<AvailMock> avail;
    sc_vector<DpMock> dp;
    emu::Scan dut;

    // the test's own copy of the external tables, in pi space
    std::vector<Bits> avail_now;
    std::vector<uint32_t> dp_now;
    Bits has_now;

    Harness(const Tables& tb)
        : t(tb), clk("clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          rd_offset("rd_offset", tb.banks), dp_word("dp_word", tb.banks),
          available_word("available_word", tb.banks),
          avail("avail"), dp("dp"),
          dut("scan", tb.banks, tb.depth, tb.dmax, tb.entries, tb.n_fault, tb.fid_bits,
              tb.weight_bits, tb.vw_bits, tb.m, tb.slots, tb.index_bits, tb.pos_bits,
              tb.info_bits, 0),
          avail_now(tb.width), dp_now(tb.width, 0), has_now(tb.width) {
        avail.init(t.banks, [&](const char* n, std::size_t) { return new AvailMock(n, t.depth, t.dmax); });
        dp.init(t.banks, [&](const char* n, std::size_t) { return new DpMock(n, t.depth); });
        dut.clk(clk); dut.rst(rst); dut.step_start(step_start);
        dut.cluster_checks(cluster_checks); dut.has_available(has_available);
        for (int b = 0; b < t.banks; ++b) {
            dut.rd_offset[b](rd_offset[b]);
            dut.available_word[b](available_word[b]);
            dut.dp_word[b](dp_word[b]);
            avail[b].addr(rd_offset[b]); avail[b].data(available_word[b]);
            dp[b].addr(rd_offset[b]); dp[b].data(dp_word[b]);
            dut.load_bank(b, t.dir + "/mem/base/base_bank" + two(b) + ".mem",
                          t.dir + "/mem/fault_id_store/fault_id_store_bank" + two(b) + ".mem",
                          t.dir + "/mem/weight_store/weight_store_bank" + two(b) + ".mem", t.fmt);
        }
        dut.load_fault_tables(t.dir + "/mem/fault_to_checks.mem",
                              t.dir + "/mem/fault_positions/fault_positions.mem",
                              t.dir + "/mem/fault_info/fault_info.mem", t.fmt);
        dut.winner_valid(winner_valid); dut.winner_found(winner_found);
        dut.winner_fault(winner_fault); dut.winner_vw(winner_vw);
        dut.winner_checks(winner_checks); dut.winner_positions(winner_positions);
        dut.winner_info(winner_info); dut.step_done(step_done); dut.busy(busy);
        step_start.write(false); cluster_checks.write(Bits(t.width)); has_available.write(Bits(t.width));
        reset_tables();
    }
    void settle() { sc_start(SC_ZERO_TIME); sc_start(SC_ZERO_TIME); }
    void edge()   { sc_start(10, SC_NS); }
    void reset()  { rst.write(true); edge(); rst.write(false); settle(); }

    void set_avail(int pi, const Bits& w) { avail_now[pi] = w; avail[t.bank_of(pi)].set(t.off_of(pi), w); has_now[pi] = w.any(); }
    void set_dp(int pi, uint32_t v)       { dp_now[pi] = v; dp[t.bank_of(pi)].set(t.off_of(pi), v); }
    void reset_tables() {
        for (int pi = 0; pi < t.width; ++pi) { set_avail(pi, t.avail_img[pi]); set_dp(pi, t.vw_inf()); }
        has_now = t.has_avail_img;
    }

    struct Got { std::vector<Winner> ws; std::vector<int> cycles; int done_cycle = -1; int pulses = 0; };

    // One step: step_start, winners collected until step_done.  mid_clear =
    // clear each winner's available bits when reported; dp_garbage = overwrite
    // the boundary's dp after the first winner (the cache holds the snapshot).
    Got run_step(const Bits& cluster, bool mid_clear, bool dp_garbage, int reset_at = -1) {
        Got g;
        cluster_checks.write(cluster); has_available.write(has_now);
        step_start.write(true);
        std::mt19937 grng(99);
        for (int c = 0; c < 400; ++c) {
            if (c > 0) step_start.write(false);
            rst.write(c == reset_at);
            settle();
            if (c == 0) chk(busy.read(), "busy in the step_start cycle");
            if (winner_valid.read()) {
                ++g.pulses;
                if (winner_found.read()) {
                    g.ws.push_back({winner_vw.read(), winner_fault.read()});
                    g.cycles.push_back(c);
                    // the words must be the winner's
                    const int f = int(winner_fault.read());
                    chk(to_u32(winner_checks.read(), 0, 32) != 0 || t.checks[f].empty(), "winner_checks present");
                }
                if (step_done.read()) g.done_cycle = c;
            } else {
                chk(!step_done.read(), "step_done only with winner_valid");
                chk(!winner_found.read() && winner_fault.read() == 0, "winner outputs zero when not valid");
            }
            edge();
            if (reset_at >= 0 && c >= reset_at) { rst.write(false); settle(); break; }
            // after the edge: the grow top's writes land here
            if (winner_valid.read() && winner_found.read()) {
            }
            if (!g.ws.empty() && g.cycles.back() == c) {
                const int f = int(g.ws.back().fault);
                if (mid_clear)
                    for (std::size_t i = 0; i < t.checks[f].size(); ++i) {
                        Bits w = avail_now[t.checks[f][i]]; w[t.positions[f][i]] = 0;
                        set_avail(t.checks[f][i], w);
                    }
                if (dp_garbage && g.ws.size() == 1)
                    for (int pi = 0; pi < t.width; ++pi)
                        if (cluster[pi]) set_dp(pi, grng() % t.vw_inf());
            }
            if (g.done_cycle >= 0) break;
        }
        return g;
    }
};

Bits random_cluster(const Tables& t, std::mt19937& rng, int max_checks) {
    Bits c(t.width);
    const int n = 1 + rng() % max_checks;
    for (int k = 0; k < n; ++k) {
        int pi = rng() % t.width;
        if (t.avail_img[pi].any() || rng() % 4 == 0) c[pi] = 1;   // mostly real checks, some holes/empties
    }
    return c;
}

bool same(const std::vector<Winner>& a, const std::vector<Winner>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].vw != b[i].vw || a[i].fault != b[i].fault) return false;
    return true;
}
std::string show(const std::vector<Winner>& ws) {
    std::string s;
    for (auto& w : ws) s += "(" + std::to_string(w.vw) + "," + std::to_string(w.fault) + ") ";
    return s;
}

}  // namespace

int sc_main(int argc, char* argv[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    if (argc < 2) { std::cout << "usage: test_scan <results dir>\n"; return 2; }
    Tables t = Tables::load(argv[1]);
    std::cout << "tables: " << t.banks << " banks x " << t.depth << ", " << t.n_fault
              << " faults, dmax " << t.dmax << ", m " << t.m << "\n";
    Harness h(t);
    h.reset();
    std::mt19937 rng(20261019);

    // --- 1. zero-gap timing: <= 1 check per bank, all entries eligible, dp 0 ---
    {
        Bits c(t.width);
        for (int b = 0; b < t.banks; ++b)
            for (int o = 0; o < t.depth; ++o) {
                int pi = o * t.banks + b;
                if (t.avail_img[pi].any()) { c[pi] = 1; h.set_dp(pi, 0); break; }
            }
        auto ref = ref_scan(t, c, h.has_now, h.dp_now, h.avail_now);
        auto g = h.run_step(c, false, false);
        chk(same(g.ws, ref), "timing step: winners " + show(g.ws) + " vs " + show(ref));
        for (std::size_t k = 0; k < g.cycles.size(); ++k)
            chk(g.cycles[k] == 3 * int(k + 1), "winner " + std::to_string(k + 1) + " at cycle " +
                std::to_string(g.cycles[k]) + ", expected " + std::to_string(3 * (k + 1)));
        chk(g.done_cycle == 3 * int(g.pulses), "step_done at cycle 3*pulses");
        chk(!h.busy.read(), "idle after step_done");
    }

    // --- 2. empty boundary ---
    {
        Bits c(t.width);
        auto g = h.run_step(c, false, false);
        chk(g.ws.empty() && g.pulses == 1 && g.done_cycle == 3, "empty boundary: one empty winner at cycle 3");
    }

    // --- 3. random steps, with absorption carried forward ---
    h.reset_tables();
    for (int pi = 0; pi < t.width; ++pi) h.set_dp(pi, (rng() % 5 == 0) ? t.vw_inf() : rng() % 200);
    int n_full = 0, n_short = 0;
    for (int s = 0; s < 300; ++s) {
        if (s % 50 == 49) {                                        // re-seed the tables now and then
            h.reset_tables();
            for (int pi = 0; pi < t.width; ++pi) h.set_dp(pi, (rng() % 5 == 0) ? t.vw_inf() : rng() % 200);
        }
        // every third step: a tiny cluster with few available entries, so the step ends early
        Bits c = random_cluster(t, rng, (s % 3 == 0) ? 2 : 24);
        if (s % 3 == 0)
            for (int pi = 0; pi < t.width; ++pi)
                if (c[pi]) {
                    Bits w = t.avail_img[pi];
                    for (int i = 0; i < t.dmax; ++i) if (rng() % 12 != 0) w[i] = 0;   // keep ~1/12
                    h.set_avail(pi, w);
                }
        auto ref = ref_scan(t, c, h.has_now, h.dp_now, h.avail_now);
        auto g = h.run_step(c, /*mid_clear=*/true, /*dp_garbage=*/(s % 5 == 0));
        chk(same(g.ws, ref), "random step " + std::to_string(s) + ": " + show(g.ws) + " vs " + show(ref));
        chk(g.done_cycle >= 0, "random step " + std::to_string(s) + ": step_done");
        chk(g.pulses == int(ref.size()) + (int(ref.size()) < t.m ? 1 : 0),
            "random step " + std::to_string(s) + ": pulse count");
        if (int(ref.size()) == t.m) ++n_full; else ++n_short;
        // absorption: dp min-update for the winners' checks (the real update)
        for (auto& w : g.ws)
            for (int pi : t.checks[w.fault]) h.set_dp(pi, std::min(h.dp_now[pi], w.vw));
    }
    std::cout << "random steps: " << n_full << " full, " << n_short << " ended early\n";
    chk(n_full > 20 && n_short > 20, "both full and early-ending steps were exercised");

    // --- 4. reset mid-step, then a clean step ---
    {
        Bits c = random_cluster(t, rng, 24);
        h.run_step(c, false, false, /*reset_at=*/4);
        chk(!h.busy.read(), "idle after reset");
        Bits c2 = random_cluster(t, rng, 24);
        auto ref = ref_scan(t, c2, h.has_now, h.dp_now, h.avail_now);
        auto g = h.run_step(c2, true, false);
        chk(same(g.ws, ref), "step after reset: " + show(g.ws) + " vs " + show(ref));
    }

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
