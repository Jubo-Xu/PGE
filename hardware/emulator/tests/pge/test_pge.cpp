// test_pge.cpp - replay a grow vector set through the PGE top.
//
// Usage: test_pge <table set dir> <vectors dir>  (grow_*.mem + grow_round_word).
// Feeds each shot's rounds one at a time (the next only when the top is quiet:
// IDLE or WAIT with nothing buffered) and checks that the top issues exactly
// the recorded seeds and starts and that Grow answers every step as recorded.
// A recorded n_logical > 0 must end the shot with a reject one cycle after its
// done (consumed = arrived = that round + 1); the remaining rounds are fed back
// to back and must be ignored.  Otherwise an accept after the last round.
// Timing: start one cycle after its done, seeds back to back (one gap allowed),
// result outputs 0 without result_valid.  PGE_TRACE=<shot> prints one shot.
#include <systemc>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "lib/memfile.hpp"
#include "nlohmann/json.hpp"
#include "pge/pge.hpp"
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

// ---------------------------------------------------------------- tables --
struct Tables {
    int banks, depth, width, n_fault, dmax, entries, fid_bits, weight_bits, vw_bits, slots,
        index_bits, pos_bits, info_bits;
    std::string fmt, dir;

    static Tables load(const std::string& dir) {
        Tables t; t.dir = dir;
        std::ifstream mf(dir + "/manifest.json");
        if (!mf) throw std::runtime_error("cannot open " + dir + "/manifest.json");
        json man; mf >> man;
        const auto& part = man.at("partition");
        const auto& mem = man.at("memories");
        t.banks = part.at("banks"); t.depth = part.at("max_depth"); t.width = part.at("width");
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
        return t;
    }
};

// --------------------------------------------------------------- vectors --
struct Op { int kind; int idx; };   // kind 1 seed / 2 step, idx into that kind's arrays

struct Vectors {
    int width, banks, m, slot_bits, C, n_obs, round_bits, vw_bits, index_bits, nl_bits, total_rounds;
    uint32_t over_grow;
    std::vector<Bits> seed_check, seed_slot;
    std::vector<Bits> step_slot, step_round, step_syndrome, step_prev_valid, step_paused, step_unpause_round;
    std::vector<Bits> exp_cluster_valid, exp_n_logical, exp_merged, exp_pause_req, exp_pause_round;
    std::vector<Bits> round_word;             // [shot * total_rounds + r]
    std::vector<std::vector<Op>> shots;       // the ops of every shot

    static Vectors load(const std::string& dir) {
        Vectors v;
        std::ifstream mf(dir + "/manifest.json");
        if (!mf) throw std::runtime_error("cannot open " + dir + "/manifest.json");
        json man; mf >> man;
        v.width = man.at("width"); v.banks = man.at("banks"); v.m = man.at("m");
        v.slot_bits = man.at("slot_bits"); v.C = 1 << v.slot_bits;
        v.n_obs = man.at("n_obs"); v.round_bits = man.at("round_bits");
        v.vw_bits = man.at("vw_bits"); v.index_bits = man.at("index_bits");
        v.nl_bits = man.at("n_logical_bits"); v.total_rounds = man.at("total_rounds");
        v.over_grow = man.at("over_grow");
        const std::string fmt = man.at("mem_format");
        auto rd = [&](const std::string& name, int w) { return emu::load_mem(dir + "/grow_" + name + ".mem", w, fmt); };
        const std::vector<Bits> ops = rd("ops", 2);
        v.seed_check = rd("seed_check", v.index_bits); v.seed_slot = rd("seed_slot", v.slot_bits);
        v.step_slot = rd("step_slot", v.slot_bits); v.step_round = rd("step_round", v.round_bits);
        v.step_syndrome = rd("step_syndrome", v.width); v.step_prev_valid = rd("step_prev_valid", 1);
        v.step_paused = rd("step_paused", v.C);
        v.step_unpause_round = rd("step_unpause_round", v.C * v.round_bits);
        v.exp_cluster_valid = rd("exp_cluster_valid", 1); v.exp_n_logical = rd("exp_n_logical", v.nl_bits);
        v.exp_merged = rd("exp_merged", v.C); v.exp_pause_req = rd("exp_pause_req", 1);
        v.exp_pause_round = rd("exp_pause_round", v.round_bits);
        v.round_word = rd("round_word", v.width);
        int seeds = 0, steps = 0;
        for (const Bits& o : ops) {
            const uint32_t kind = to_u32(o);
            if (kind == 0)      v.shots.push_back({});
            else if (kind == 1) v.shots.back().push_back({1, seeds++});
            else                v.shots.back().push_back({2, steps++});
        }
        if (int(v.round_word.size()) != int(v.shots.size()) * v.total_rounds)
            throw std::runtime_error("round_word line count != shots * total_rounds");
        if (int(man.at("n_shots")) != int(v.shots.size()))
            throw std::runtime_error("vector set is truncated");
        return v;
    }
};

// --------------------------------------------------------------- harness --
struct Harness {
    const Tables& t;
    const Vectors& v;
    sc_clock clk;
    sc_signal<bool> rst, round_valid, round_first, round_last, round_fired;
    sc_signal<Bits> round_bits;
    sc_signal<uint32_t> over_grow_step;
    sc_signal<bool> result_valid, accept, reject, stuck;
    sc_signal<uint32_t> consumed_round, arrived_round, n_logical;
    emu::PGE dut;

    static emu::PGEParams params(const Tables& t, const Vectors& v) {
        emu::PGEParams p;
        emu::GrowParams& g = p.grow;
        g.width = t.width; g.banks = t.banks; g.dmax = t.dmax; g.entries = t.entries;
        g.n_fault = t.n_fault; g.fid_bits = t.fid_bits; g.weight_bits = t.weight_bits;
        g.vw_bits = t.vw_bits; g.m = v.m; g.slot_bits = v.slot_bits; g.clusters = v.C;
        g.checks_per_fault = t.slots; g.index_bits = t.index_bits; g.pos_bits = t.pos_bits;
        g.n_obs = v.n_obs; g.round_bits = v.round_bits; g.min_tree_stages = 0;
        g.rref_banks = t.banks; g.rref_depth = t.width / t.banks;
        if (t.info_bits != v.n_obs + v.round_bits)
            throw std::runtime_error("fault_info width != n_obs + round_bits");
        p.total_rounds = v.total_rounds; p.og_bits = 8; p.take_mode = 1;
        return p;
    }

    Harness(const Tables& tb, const Vectors& vb)
        : t(tb), v(vb), clk("clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          dut("pge", params(tb, vb)) {
        dut.clk(clk); dut.rst(rst);
        dut.round_valid(round_valid); dut.round_first(round_first); dut.round_last(round_last);
        dut.round_fired(round_fired); dut.round_bits(round_bits); dut.over_grow_step(over_grow_step);
        dut.result_valid(result_valid); dut.accept(accept); dut.reject(reject); dut.stuck(stuck);
        dut.consumed_round(consumed_round); dut.arrived_round(arrived_round); dut.n_logical(n_logical);
        for (int b = 0; b < t.banks; ++b)
            dut.load_bank(b, t.dir + "/mem/base/base_bank" + two(b) + ".mem",
                          t.dir + "/mem/fault_id_store/fault_id_store_bank" + two(b) + ".mem",
                          t.dir + "/mem/weight_store/weight_store_bank" + two(b) + ".mem",
                          t.dir + "/mem/available/available_bank" + two(b) + ".mem", t.fmt);
        dut.load_fault_tables(t.dir + "/mem/fault_to_checks.mem",
                              t.dir + "/mem/fault_positions/fault_positions.mem",
                              t.dir + "/mem/fault_info/fault_info.mem", t.fmt);
        dut.load_has_available_image(t.dir + "/mem/has_available/has_available.mem", t.fmt);
        round_bits.write(Bits(t.width));
        over_grow_step.write(v.over_grow);
        idle();
    }
    void settle() {
        for (int i = 0; i < 64 && sc_pending_activity_at_current_time(); ++i)
            sc_start(SC_ZERO_TIME);
    }
    void edge() { sc_start(10, SC_NS); }
    void idle() { rst.write(false); round_valid.write(false); round_first.write(false); round_last.write(false); }

    // ---- the shot being played ----
    int shot = -1;
    const std::vector<Op>* ops = nullptr;
    std::size_t op_i = 0;
    int  step_in_flight = -1;       // vector step index of the started step
    int  last_step = -1;            // the last step that reached done
    bool shot_closed = false;       // early reject: no more ops expected
    int  reject_due = -1;           // cycle in which the reject result must show
    int  rounds_fed = 0;
    bool result_seen = false;
    long cycle = 0;
    // timing (gaps are only asserted when no round was pushed in between)
    long last_seed_cycle = -1, last_done_cycle = -1, last_push_cycle = -1;
    int  prev_event = 0;            // 1 seed, 2 start, 3 done
    std::map<std::string, std::map<long, int>> gaps;
    // stats
    int accepted = 0, rejected = 0, skipped_ops = 0, seeds = 0, steps = 0;

    std::string w() const { return "shot " + std::to_string(shot) + " c" + std::to_string(cycle); }

    void gap(const std::string& kind, long from) {
        if (from >= 0) ++gaps[kind][cycle - from];
    }

    const std::vector<Op> no_ops;   // after the last shot

    void begin_shot(int s) {
        shot = s; ops = s < int(v.shots.size()) ? &v.shots[s] : &no_ops; op_i = 0; step_in_flight = -1; last_step = -1;
        shot_closed = false; reject_due = -1; rounds_fed = 0; result_seen = false;
        prev_event = 0; last_seed_cycle = last_done_cycle = -1;
    }

    // what the top does this cycle, checked against the recording
    void observe() {
        const emu::Grow& g = dut.grow();
        const bool sv = dut.peek_seed_valid(), st = g.start.read(), dn = g.done.read();
        const char* tr = std::getenv("PGE_TRACE");
        if (tr && std::atoi(tr) == shot)
            std::cout << "  " << w() << " state " << dut.peek_state() << " consumed " << dut.peek_consumed()
                      << " arrived " << dut.peek_arrived() << " seed " << sv << " start " << st
                      << " done " << dn << " busy " << g.busy.read() << " result " << result_valid.read() << "\n";

        chk(!(sv && st), w() + ": seed and start in one cycle");
        if (sv) {
            const bool expected = !shot_closed && op_i < ops->size() && (*ops)[op_i].kind == 1;
            chk(expected, w() + ": unexpected seed check " + std::to_string(dut.peek_seed_check()) +
                          " slot " + std::to_string(dut.peek_seed_slot()));
            if (expected) {
                const int k = (*ops)[op_i].idx;
                chk(dut.peek_seed_check() == to_u32(v.seed_check[k]),
                    w() + " seed " + std::to_string(k) + ": check " + std::to_string(dut.peek_seed_check()) +
                    " vs " + std::to_string(to_u32(v.seed_check[k])));
                chk(dut.peek_seed_slot() == to_u32(v.seed_slot[k]), w() + " seed " + std::to_string(k) + ": slot");
                ++op_i; ++seeds;
            }
            if (prev_event == 1)      { gap("seed->seed", last_seed_cycle); if (last_push_cycle < last_seed_cycle) chk(cycle - last_seed_cycle <= 2, w() + ": seed gap"); }
            else if (prev_event == 3) { gap("done->seed", last_done_cycle); if (last_push_cycle < last_done_cycle) chk(cycle - last_done_cycle <= 2, w() + ": done to seed gap"); }
            last_seed_cycle = cycle; prev_event = 1;
        }
        if (st) {
            const bool expected = !shot_closed && op_i < ops->size() && (*ops)[op_i].kind == 2;
            chk(expected, w() + ": unexpected start slot " + std::to_string(g.start_slot.read()));
            if (expected) {
                const int s = (*ops)[op_i].idx;
                const std::string ws = w() + " step " + std::to_string(s);
                chk(g.start_slot.read() == to_u32(v.step_slot[s]), ws + ": slot " + std::to_string(g.start_slot.read()) +
                    " vs " + std::to_string(to_u32(v.step_slot[s])));
                chk(g.current_round.read() == to_u32(v.step_round[s]), ws + ": round");
                chk(g.syndrome.read() == v.step_syndrome[s], ws + ": syndrome");
                chk(g.prev_cluster_valid.read() == (v.step_prev_valid[s][0] == 1), ws + ": prev_cluster_valid");
                bool pb = true, ub = true;
                std::string diff;
                for (int c = 0; c < v.C; ++c) {
                    if (g.paused[c].read() != (v.step_paused[s][c] == 1)) {
                        pb = false;
                        diff += " slot " + std::to_string(c) + " (top " + std::to_string(g.paused[c].read()) +
                                " active " + std::to_string(dut.peek_active(c)) + ")";
                    }
                    if (v.step_paused[s][c] == 1 &&
                        g.unpause_round[c].read() != emu::extract(v.step_unpause_round[s], c * v.round_bits, v.round_bits)) ub = false;
                }
                chk(pb, ws + ": paused bus:" + diff);
                chk(ub, ws + ": unpause_round bus");
                step_in_flight = s;
                ++op_i; ++steps;
            }
            if (prev_event == 1)      { gap("seed->start", last_seed_cycle); if (last_push_cycle < last_seed_cycle) chk(cycle - last_seed_cycle <= 2, w() + ": seed to start gap"); }
            else if (prev_event == 3) { gap("done->start", last_done_cycle); if (last_push_cycle < last_done_cycle) chk(cycle - last_done_cycle == 1, w() + ": start one cycle after done"); }
            prev_event = 2;
        }
        if (dn) {
            chk(step_in_flight >= 0, w() + ": done without a start");
            if (step_in_flight >= 0) {
                const int s = step_in_flight;
                const std::string ws = w() + " step " + std::to_string(s);
                chk(g.cluster_valid.read() == (v.exp_cluster_valid[s][0] == 1), ws + ": cluster_valid");
                chk(g.n_logical.read() == to_u32(v.exp_n_logical[s]), ws + ": n_logical");
                chk(g.merged_clusters.read() == v.exp_merged[s], ws + ": merged_clusters");
                chk(g.pause_req.read() == (v.exp_pause_req[s][0] == 1), ws + ": pause_req");
                chk(!g.stuck.read(), ws + ": not stuck");
                last_step = s; step_in_flight = -1;
                if (to_u32(v.exp_n_logical[s]) != 0) {
                    // the model keeps going; the top must stop here
                    shot_closed = true; reject_due = int(cycle) + 1;
                    skipped_ops += int(ops->size() - op_i);
                }
            }
            last_done_cycle = cycle; prev_event = 3;
        }
        if (result_valid.read()) {
            chk(!result_seen, w() + ": second result");
            const bool rej_ok = shot_closed && reject_due == cycle;
            const bool acc_ok = !shot_closed && rounds_fed == v.total_rounds && op_i == ops->size();
            chk(rej_ok || acc_ok, w() + ": unexpected result");
            if (rej_ok) {
                chk(reject.read() && !accept.read(), w() + ": reject");
                const uint32_t r1 = to_u32(v.step_round[last_step]) + 1;
                chk(consumed_round.read() == r1 && arrived_round.read() == r1,
                    w() + ": reject at round " + std::to_string(r1) + " (consumed " + std::to_string(consumed_round.read()) +
                    ", arrived " + std::to_string(arrived_round.read()) + ")");
                chk(n_logical.read() == to_u32(v.exp_n_logical[last_step]), w() + ": reject n_logical");
                ++rejected;
            } else if (acc_ok) {
                chk(accept.read() && !reject.read(), w() + ": accept");
                chk(consumed_round.read() == uint32_t(v.total_rounds) && arrived_round.read() == uint32_t(v.total_rounds),
                    w() + ": accept consumed / arrived");
                chk(n_logical.read() == (last_step >= 0 ? to_u32(v.exp_n_logical[last_step]) : 0u), w() + ": accept n_logical");
                ++accepted;
            }
            chk(!stuck.read(), w() + ": not stuck");
            result_seen = true;
        } else {
            chk(!accept.read() && !reject.read() && !stuck.read() && consumed_round.read() == 0 &&
                arrived_round.read() == 0 && n_logical.read() == 0, w() + ": results 0 without result_valid");
            if (reject_due == cycle) chk(false, w() + ": reject result missing one cycle after done");
        }
    }

    // one cycle: inputs already driven; observe, then the edge
    void run_cycle() { settle(); observe(); edge(); ++cycle; idle(); }

    void push_round(int r) {
        const Bits& word = v.round_word[std::size_t(shot) * v.total_rounds + r];
        round_valid.write(true); round_first.write(r == 0); round_last.write(r == v.total_rounds - 1);
        round_fired.write(word.any()); round_bits.write(word);
        last_push_cycle = cycle;
        run_cycle();
        ++rounds_fed;
    }
    bool quiet() const {
        const int s = dut.peek_state();
        return (s == emu::PGE::S_IDLE || s == emu::PGE::S_WAIT) && dut.peek_consumed() == dut.peek_arrived();
    }
    // run until the top is quiet or the shot has its result
    void run_until_quiet() {
        for (int n = 0; n < 200000; ++n) {
            settle();
            if (result_seen || quiet()) return;
            run_cycle();
        }
        chk(false, w() + ": not quiet after 200000 cycles");
    }
    void run_until_result() {
        for (int n = 0; n < 200000; ++n) {
            settle();
            if (result_seen) return;
            run_cycle();
        }
        chk(false, w() + ": no result after 200000 cycles");
    }

    void play_shot(int s) {
        begin_shot(s);
        for (int r = 0; r < v.total_rounds; ++r) {
            push_round(r);
            if (!result_seen) run_until_quiet();
            // after an early reject the remaining rounds go in back to back
        }
        run_until_result();
        if (!shot_closed) chk(op_i == ops->size(), w() + ": every recorded op issued (" + std::to_string(op_i) +
                              " of " + std::to_string(ops->size()) + ")");
        chk(step_in_flight < 0, w() + ": no step left in flight");
    }
};

}  // namespace

int sc_main(int argc, char* argv[]) {
    if (argc != 3) { std::cerr << "usage: test_pge <table set dir> <vectors dir>\n"; return 2; }
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    const Tables  t = Tables::load(argv[1]);
    const Vectors v = Vectors::load(argv[2]);
    if (t.width != v.width || t.banks != v.banks)
        throw std::runtime_error("vectors were made for a different table set");
    std::cout << "tables " << argv[1] << "\nvectors " << argv[2] << ": " << v.shots.size()
              << " shots, " << v.total_rounds << " rounds, m " << v.m << ", C " << v.C
              << ", over_grow " << v.over_grow << "\n";

    Harness h(t, v);
    h.rst.write(true); h.settle(); h.edge(); h.rst.write(false);
    // the walk after rst; the state machine waits for it
    for (int n = 0; n < t.depth + 8 && h.dut.peek_state() != emu::PGE::S_IDLE; ++n) h.run_cycle();
    chk(h.dut.peek_state() == emu::PGE::S_IDLE, "IDLE after the reset walk");

    for (int s = 0; s < int(v.shots.size()); ++s) h.play_shot(s);
    // a few cycles after the last shot: nothing may happen
    h.begin_shot(int(v.shots.size()));
    h.shot_closed = true;
    for (int n = 0; n < t.depth + 8; ++n) h.run_cycle();

    std::cout << "shots " << v.shots.size() << ": accepted " << h.accepted << ", rejected " << h.rejected
              << " (" << h.skipped_ops << " recorded ops skipped after the reject), seeds " << h.seeds
              << ", steps " << h.steps << ", cycles " << h.cycle << "\n";
    for (const auto& kv : h.gaps) {
        std::cout << kv.first << " gaps:";
        for (const auto& g : kv.second) std::cout << " " << g.first << ":" << g.second;
        std::cout << "\n";
    }
    std::cout << (all_passed ? "PASS" : "FAIL") << " (" << n_checks << " checks, " << n_fail << " failed)\n";
    return all_passed ? 0 : 1;
}
