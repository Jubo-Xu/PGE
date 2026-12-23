// test_grow.cpp - replay a grow vector set through Grow.
//
// Usage: test_grow <table set dir> <vectors dir>  (the compiler's manifest.json
// + mem/, and gen_grow_vectors.py's grow_*.mem recording of the golden model).
// Plays the sequencer: shot_reset, seed or start per recorded op, and checks
// per winner found / fault / vw / absorb; per step the done outputs, no beat
// in a no-beat step, done at step_done + 1 (no beat) or >= + 2, and with
// --state the tables after the step; per seed the seeded check's row, owner
// and dp; per shot the walk and the restored image.  Per-beat c_idx is not
// compared (see grow.hpp).  GROW_TRACE=<step> prints one step.
#include <systemc>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <iostream>
#include <string>
#include <vector>

#include "lib/memfile.hpp"
#include "nlohmann/json.hpp"
#include "pge/grow.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;
using nlohmann::json;

namespace {

bool all_passed = true;
int  n_checks = 0, n_fail = 0;
void chk(bool c, const std::string& what) {
    ++n_checks;
    if (!c) {
        all_passed = false;
        if (++n_fail <= 60) std::cout << "  FAIL: " << what << "\n";
    }
}

uint32_t to_u32(const Bits& b, int lo = 0, int n = 32) {
    uint32_t v = 0;
    for (int i = 0; i < n && lo + i < int(b.size()); ++i) if (b[lo + i]) v |= (1u << i);
    return v;
}
std::string two(int b) { return (b < 10 ? "0" : "") + std::to_string(b); }
int clog2(int n) { int b = 0; while ((1 << b) < n) ++b; return b < 1 ? 1 : b; }

// ---------------------------------------------------------------- tables --
struct Tables {
    int banks, depth, width, bank_bits, n_fault, dmax, entries, fid_bits, weight_bits,
        vw_bits, slots, index_bits, pos_bits, info_bits;
    std::string fmt, dir;
    std::vector<Bits> avail_img;   // [pi]
    Bits has_avail_img;            // [width]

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
        const auto& f2c = mem.at("fault_to_checks").at("entry");
        t.slots = f2c.at("slots"); t.index_bits = f2c.at("index_bits");
        t.pos_bits = mem.at("fault_positions").at("entry").at("slot_bits");
        t.info_bits = mem.at("fault_info").at("word_bits");
        t.dmax = mem.at("available").at("word_bits");
        std::vector<std::vector<Bits>> avail_b(t.banks);
        for (int b = 0; b < t.banks; ++b)
            avail_b[b] = emu::load_mem(dir + "/mem/available/available_bank" + two(b) + ".mem", t.dmax, t.fmt);
        t.avail_img.resize(t.width);
        for (int pi = 0; pi < t.width; ++pi) t.avail_img[pi] = avail_b[t.bank_of(pi)][t.off_of(pi)];
        t.has_avail_img = emu::load_mem(dir + "/mem/has_available/has_available.mem", t.width, t.fmt).at(0);
        return t;
    }
};

// --------------------------------------------------------------- vectors --
struct Vectors {
    int width, banks, m, slot_bits, C, n_obs, round_bits, vw_bits, fid_bits, index_bits, nl_bits;
    bool state;
    std::vector<Bits> ops, seed_check, seed_slot;
    std::vector<Bits> step_slot, step_round, step_syndrome, step_prev_valid, step_paused,
                      step_unpause_round, step_n_winners;
    std::vector<Bits> winner_found, winner_fault, winner_vw, winner_absorb;
    std::vector<Bits> exp_sent, exp_cluster_valid, exp_n_logical, exp_merged, exp_pause_req,
                      exp_pause_round;
    std::vector<Bits> st_has_available, st_owned, st_owner, st_cluster_row, st_dp;

    static Vectors load(const std::string& dir) {
        Vectors v;
        std::ifstream mf(dir + "/manifest.json");
        if (!mf) throw std::runtime_error("cannot open " + dir + "/manifest.json");
        json man; mf >> man;
        v.width = man.at("width"); v.banks = man.at("banks"); v.m = man.at("m");
        v.slot_bits = man.at("slot_bits"); v.C = 1 << v.slot_bits;
        v.n_obs = man.at("n_obs"); v.round_bits = man.at("round_bits");
        v.vw_bits = man.at("vw_bits"); v.fid_bits = man.at("fid_bits");
        v.index_bits = man.at("index_bits"); v.nl_bits = man.at("n_logical_bits");
        v.state = man.at("state");
        const std::string fmt = man.at("mem_format");
        // the set's files carry a grow_ prefix (see gen_grow_vectors.py)
        auto rd = [&](const std::string& name, int w) { return emu::load_mem(dir + "/grow_" + name + ".mem", w, fmt); };
        v.ops = rd("ops", 2);
        v.seed_check = rd("seed_check", v.index_bits); v.seed_slot = rd("seed_slot", v.slot_bits);
        v.step_slot = rd("step_slot", v.slot_bits); v.step_round = rd("step_round", v.round_bits);
        v.step_syndrome = rd("step_syndrome", v.width); v.step_prev_valid = rd("step_prev_valid", 1);
        v.step_paused = rd("step_paused", v.C);
        v.step_unpause_round = rd("step_unpause_round", v.C * v.round_bits);
        v.step_n_winners = rd("step_n_winners", clog2(v.m + 1));
        v.winner_found = rd("winner_found", 1); v.winner_fault = rd("winner_fault", v.fid_bits);
        v.winner_vw = rd("winner_vw", v.vw_bits); v.winner_absorb = rd("winner_absorb", 1);
        v.exp_sent = rd("exp_sent", 1); v.exp_cluster_valid = rd("exp_cluster_valid", 1);
        v.exp_n_logical = rd("exp_n_logical", v.nl_bits); v.exp_merged = rd("exp_merged", v.C);
        v.exp_pause_req = rd("exp_pause_req", 1); v.exp_pause_round = rd("exp_pause_round", v.round_bits);
        if (v.state) {
            v.st_has_available = rd("st_has_available", v.width); v.st_owned = rd("st_owned", v.width);
            v.st_owner = rd("st_owner", v.width * v.slot_bits);
            v.st_cluster_row = rd("st_cluster_row", v.width); v.st_dp = rd("st_dp", v.width * v.vw_bits);
        }
        const auto& counts = man.at("file_line_counts");
        if (int(counts.at("ops")) != int(v.ops.size()) || int(counts.at("winner_found")) != int(v.winner_found.size()))
            throw std::runtime_error("vector set is truncated");
        return v;
    }
};

// --------------------------------------------------------------- harness --
struct Harness {
    const Tables& t;
    const Vectors& v;
    sc_clock clk;
    sc_signal<bool> rst, shot_reset, seed_valid, start, prev_cluster_valid;
    sc_signal<uint32_t> seed_check, seed_slot, start_slot, current_round;
    sc_signal<Bits> syndrome;
    sc_vector<sc_signal<bool>> paused;
    sc_vector<sc_signal<uint32_t>> unpause_round;
    sc_signal<bool> busy, done, cluster_valid, pause_req, stuck;
    sc_signal<Bits> owned_checks, merged_clusters;
    sc_signal<uint32_t> n_logical, pause_round;
    emu::Grow dut;

    static emu::GrowParams params(const Tables& t, const Vectors& v) {
        emu::GrowParams p;
        p.width = t.width; p.banks = t.banks; p.dmax = t.dmax; p.entries = t.entries;
        p.n_fault = t.n_fault; p.fid_bits = t.fid_bits; p.weight_bits = t.weight_bits;
        p.vw_bits = t.vw_bits; p.m = v.m; p.slot_bits = v.slot_bits; p.clusters = v.C;
        p.checks_per_fault = t.slots; p.index_bits = t.index_bits; p.pos_bits = t.pos_bits;
        p.n_obs = v.n_obs; p.round_bits = v.round_bits; p.min_tree_stages = 0;
        p.rref_banks = t.banks; p.rref_depth = t.width / t.banks;
        if (t.info_bits != v.n_obs + v.round_bits)
            throw std::runtime_error("fault_info width != n_obs + round_bits");
        return p;
    }

    Harness(const Tables& tb, const Vectors& vb)
        : t(tb), v(vb), clk("clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          paused("paused", vb.C), unpause_round("unpause_round", vb.C),
          dut("grow", params(tb, vb)) {
        dut.clk(clk); dut.rst(rst); dut.shot_reset(shot_reset);
        dut.seed_valid(seed_valid); dut.seed_check(seed_check); dut.seed_slot(seed_slot);
        dut.start(start); dut.start_slot(start_slot); dut.current_round(current_round);
        dut.syndrome(syndrome); dut.prev_cluster_valid(prev_cluster_valid);
        for (int c = 0; c < v.C; ++c) { dut.paused[c](paused[c]); dut.unpause_round[c](unpause_round[c]); }
        dut.busy(busy); dut.owned_checks(owned_checks); dut.done(done);
        dut.cluster_valid(cluster_valid); dut.n_logical(n_logical);
        dut.merged_clusters(merged_clusters); dut.pause_req(pause_req);
        dut.pause_round(pause_round); dut.stuck(stuck);
        for (int b = 0; b < t.banks; ++b)
            dut.load_bank(b, t.dir + "/mem/base/base_bank" + two(b) + ".mem",
                          t.dir + "/mem/fault_id_store/fault_id_store_bank" + two(b) + ".mem",
                          t.dir + "/mem/weight_store/weight_store_bank" + two(b) + ".mem",
                          t.dir + "/mem/available/available_bank" + two(b) + ".mem", t.fmt);
        dut.load_fault_tables(t.dir + "/mem/fault_to_checks.mem",
                              t.dir + "/mem/fault_positions/fault_positions.mem",
                              t.dir + "/mem/fault_info/fault_info.mem", t.fmt);
        dut.load_has_available_image(t.dir + "/mem/has_available/has_available.mem", t.fmt);
        syndrome.write(Bits(t.width));
        idle();
    }
    void settle() {
        for (int i = 0; i < 32 && sc_pending_activity_at_current_time(); ++i)
            sc_start(SC_ZERO_TIME);
    }
    void edge() { sc_start(10, SC_NS); }
    void idle() {
        rst.write(false); shot_reset.write(false); seed_valid.write(false); start.write(false);
    }
    // one idle cycle; returns after the edge
    void cycle() { idle(); settle(); edge(); }

    void wait_not_busy(int limit, const std::string& what) {
        int n = 0;
        for (;;) {
            settle();
            if (!busy.read()) break;
            if (++n > limit) { chk(false, what + ": still busy after " + std::to_string(limit)); break; }
            edge();
        }
    }

    // the owner slot of check pi as the tables answer it: merged_into[check_owner]
    uint32_t owner_of(int pi) const {
        return dut.tables().peek_merged_into(dut.tables().peek_owner(t.bank_of(pi), t.off_of(pi)));
    }

    // --- ops ---
    void op_shot_reset(int shot) {
        const std::string w = "shot " + std::to_string(shot) + " reset";
        shot_reset.write(true); settle();
        chk(busy.read(), w + ": busy in the shot_reset cycle");
        edge(); shot_reset.write(false);
        wait_not_busy(t.depth + 4, w);
        chk(dut.tables().peek_has_available() == t.has_avail_img, w + ": has_available image restored");
        chk(!dut.tables().peek_owned_checks().any(), w + ": owned_checks cleared");
        bool img = true;
        for (int pi = 0; pi < t.width; ++pi)
            if (dut.tables().peek_available(t.bank_of(pi), t.off_of(pi)) != t.avail_img[pi]) img = false;
        chk(img, w + ": available image restored");
    }

    void op_seed(uint32_t check, uint32_t slot, const std::string& w) {
        settle();
        chk(!busy.read(), w + ": not busy");
        seed_valid.write(true); seed_check.write(check); seed_slot.write(slot);
        settle(); edge();
        seed_valid.write(false); settle();
        chk(owned_checks.read()[check] == 1, w + ": owned_checks bit");
        Bits row(t.width); row[check] = 1;
        chk(dut.tables().peek_cluster_checks(slot) == row, w + ": row");
        chk(owner_of(check) == slot, w + ": owner");
        chk(dut.tables().peek_dp(t.bank_of(check), t.off_of(check)) == 0, w + ": dp 0");
    }

    struct Stats { int steps = 0, bypass_steps = 0, no_beat_steps = 0, winners = 0; std::map<int, int> gap; };

    void op_step(int s, int& wi, Stats& st) {
        const std::string w = "step " + std::to_string(s);
        const uint32_t g = to_u32(v.step_slot[s]);
        const int n_w = int(to_u32(v.step_n_winners[s]));
        settle();
        chk(!busy.read(), w + ": not busy before start");

        for (int c = 0; c < v.C; ++c) {
            paused[c].write(v.step_paused[s][c] == 1);
            unpause_round[c].write(emu::extract(v.step_unpause_round[s], c * v.round_bits, v.round_bits));
        }
        start.write(true); start_slot.write(g);
        current_round.write(to_u32(v.step_round[s]));
        syndrome.write(v.step_syndrome[s]);
        prev_cluster_valid.write(v.step_prev_valid[s][0] == 1);

        int cycle_n = 0, got_w = 0, step_done_cycle = -1, done_cycle = -1;
        const char* tr = std::getenv("GROW_TRACE");
        const bool trace = tr && std::atoi(tr) == s;
        for (;;) {
            settle();
            if (cycle_n > 0) start.write(false);
            if (trace)
                std::cout << "  c" << cycle_n << " state " << dut.peek_state()
                          << " winner_valid " << dut.scan().winner_valid.read()
                          << " found " << dut.scan().winner_found.read()
                          << " absorb " << dut.check().absorb.read()
                          << " step_done " << dut.scan().step_done.read()
                          << " | fifo count " << dut.fifo().peek_count()
                          << " waiting " << dut.fifo().peek_waiting()
                          << " valid " << dut.fifo().valid.read() << " last " << dut.fifo().last.read()
                          << " | engine out_valid " << dut.engine().out_valid.read()
                          << " update_finish " << dut.engine().out_update_finish.read()
                          << " | done " << done.read() << "\n";
            // busy follows the state register: low in the start cycle, high after
            if (cycle_n > 0) chk(busy.read(), w + ": busy during the step");
            if (v.exp_sent[s][0] == 0 && dut.fifo().valid.read())
                chk(false, w + ": beat to the engine in a no-beat step");
            if (dut.scan().winner_valid.read()) {
                const int k = wi + got_w;
                if (got_w < n_w) {
                    const bool exp_found = v.winner_found[k][0] == 1;
                    chk(dut.scan().winner_found.read() == exp_found, w + " winner " + std::to_string(got_w) + ": found");
                    if (exp_found) {
                        chk(dut.scan().winner_fault.read() == to_u32(v.winner_fault[k]),
                            w + " winner " + std::to_string(got_w) + ": fault " +
                            std::to_string(dut.scan().winner_fault.read()) + " vs " + std::to_string(to_u32(v.winner_fault[k])));
                        chk(dut.scan().winner_vw.read() == to_u32(v.winner_vw[k]),
                            w + " winner " + std::to_string(got_w) + ": vw");
                        chk(dut.check().absorb.read() == (v.winner_absorb[k][0] == 1),
                            w + " winner " + std::to_string(got_w) + ": absorb");
                    }
                } else {
                    chk(false, w + ": more winners than recorded");
                }
                ++got_w;
                if (dut.scan().step_done.read()) step_done_cycle = cycle_n;
            }
            if (done.read()) {
                done_cycle = cycle_n;
                chk(got_w == n_w, w + ": winner count " + std::to_string(got_w) + " vs " + std::to_string(n_w));
                chk(cluster_valid.read() == (v.exp_cluster_valid[s][0] == 1), w + ": cluster_valid");
                chk(n_logical.read() == to_u32(v.exp_n_logical[s]), w + ": n_logical");
                chk(merged_clusters.read() == v.exp_merged[s], w + ": merged_clusters");
                chk(pause_req.read() == (v.exp_pause_req[s][0] == 1), w + ": pause_req");
                chk(pause_round.read() == (v.exp_pause_req[s][0] == 1 ? to_u32(v.exp_pause_round[s]) : 0u),
                    w + ": pause_round");
                chk(!stuck.read(), w + ": not stuck");
                const bool sent = v.exp_sent[s][0] == 1;
                chk(step_done_cycle >= 0, w + ": step_done seen before done");
                if (step_done_cycle >= 0) {
                    const int gap = done_cycle - step_done_cycle;
                    ++st.gap[gap];
                    if (!sent) { chk(gap == 1, w + ": no-beat done at step_done + 1"); ++st.no_beat_steps; }
                    // verdict 2 cycles after the last beat; the bypass puts it in the step_done cycle
                    else       { chk(gap >= 2, w + ": done >= step_done + 2"); if (gap == 2) ++st.bypass_steps; }
                }
                if (v.state) {
                    chk(dut.tables().peek_has_available() == v.st_has_available[s], w + ": has_available");
                    chk(dut.tables().peek_owned_checks() == v.st_owned[s], w + ": owned_checks");
                    chk(dut.tables().peek_cluster_checks(g) == v.st_cluster_row[s], w + ": cluster_row");
                    bool owners = true, dps = true;
                    for (int pi = 0; pi < t.width; ++pi) {
                        if (v.st_owned[s][pi] && owner_of(pi) != emu::extract(v.st_owner[s], pi * v.slot_bits, v.slot_bits))
                            owners = false;
                        if (dut.tables().peek_dp(t.bank_of(pi), t.off_of(pi)) != emu::extract(v.st_dp[s], pi * v.vw_bits, v.vw_bits))
                            dps = false;
                    }
                    chk(owners, w + ": owners");
                    chk(dps, w + ": dp");
                }
            } else {
                chk(!cluster_valid.read() && n_logical.read() == 0 && !merged_clusters.read().any() &&
                    !pause_req.read() && pause_round.read() == 0 && !stuck.read(),
                    w + ": results 0 without done");
            }
            edge();
            ++cycle_n;
            if (done_cycle >= 0) break;
            if (cycle_n > 20000) { chk(false, w + ": no done after 20000 cycles"); break; }
        }
        settle();
        chk(!busy.read(), w + ": not busy the cycle after done");
        wi += n_w;
        ++st.steps; st.winners += n_w;
    }
};

}  // namespace

int sc_main(int argc, char* argv[]) {
    if (argc != 3) { std::cerr << "usage: test_grow <table set dir> <vectors dir>\n"; return 2; }
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    const Tables  t = Tables::load(argv[1]);
    const Vectors v = Vectors::load(argv[2]);
    if (t.width != v.width || t.banks != v.banks)
        throw std::runtime_error("vectors were made for a different table set");
    std::cout << "tables " << argv[1] << "\nvectors " << argv[2] << ": " << v.ops.size()
              << " ops, m " << v.m << ", C " << v.C << (v.state ? ", with state" : "") << "\n";

    Harness h(t, v);
    h.rst.write(true); h.settle(); h.edge(); h.rst.write(false);
    h.wait_not_busy(t.depth + 4, "after rst");

    Harness::Stats st;
    int shot = 0, seed = 0, step = 0, wi = 0;
    for (std::size_t i = 0; i < v.ops.size(); ++i) {
        const uint32_t kind = to_u32(v.ops[i]);
        if (kind == 0) {
            h.op_shot_reset(shot++);
        } else if (kind == 1) {
            h.op_seed(to_u32(v.seed_check[seed]), to_u32(v.seed_slot[seed]), "seed " + std::to_string(seed));
            ++seed;
        } else {
            h.op_step(step++, wi, st);
        }
        h.cycle();
    }
    chk(wi == int(v.winner_found.size()), "every recorded winner consumed");

    std::cout << "shots " << shot << ", seeds " << seed << ", steps " << st.steps
              << " (no-beat " << st.no_beat_steps << ", bypass-timed " << st.bypass_steps
              << "), winners " << st.winners << "\n";
    std::cout << "done - step_done gap histogram:";
    for (const auto& kv : st.gap) std::cout << " " << kv.first << ":" << kv.second;
    std::cout << "\n";
    std::cout << (all_passed ? "PASS" : "FAIL") << " (" << n_checks << " checks, " << n_fail << " failed)\n";
    return all_passed ? 0 : 1;
}
