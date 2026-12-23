// pge_batch.cpp - run a shot stream (gen_shot_stream.py) through the PGE top at
// an arrival schedule and record every shot's latency.
//
// Usage: pge_batch <table set dir> <stream dir> --out <dir>
//                  (--period N | --gaps g1,...,g[T-1])  [--over-grow K] [--bps m]
//                  [--shots N] [--stage2-steps S] [--no-fifo-bypass]
//                  [--late-verdict] [--seed-reg] [--strict]
// Gaps are cycles between the pushes of rounds r-1 and r, the same for every
// shot.  Shots are independent: round 0 goes in the first IDLE cycle after the
// previous shot.  A result before the last round aborts the shot (tail never
// pushed, rst pulsed one cycle).  Verdict mismatches against the stream's
// expected files are reported, not failed, unless --strict (the schedule effect:
// the top seeds every buffered round before growing, the model grows each round
// to quiescence).  Stuck is a verdict, not a failure.  Exit 1 on a protocol
// error or a --strict round mismatch.
//
// shots.csv, one row per shot:
//   shot, accept, reject, stuck, consumed_round, arrived_round, n_logical
//   c_first        cycle round 0 was pushed
//   c_last         cycle the last round was (or would have been) pushed
//   c_result       cycle of the result
//   latency        c_result - c_first
//   after_last     c_result - c_last (negative on early termination)
//   early          result before the last round
//   aborted        rst pulsed
//   reset_cycles   result to IDLE
//   expected_reject, expected_round   from the stream (-1 if absent)
//   verdict_match  reject == expected_reject (-1 if absent)
//   round_match    verdict_match and consumed_round == expected_round on a reject
// deadlines.csv, one row per shot: boundaries (pushes of rounds >= 1 checked),
//   met (top had caught up at the push), first_missed (round, -1 if none),
//   max_round_cycles (longest span from a push to the top catching up).
// summary.json: schedule, counts, total_cycles, mean / min / max / p50 / p90 /
// p99 of latency, after_last and reset_cycles for all / accepted / rejected
// shots; stage2_steps, fifo_bypass, late_verdict, seed_reg only when given.
#include <systemc>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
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

uint32_t to_u32(const Bits& b, int n = 32) {
    uint32_t v = 0;
    for (int i = 0; i < n && i < int(b.size()); ++i) if (b[i]) v |= (1u << i);
    return v;
}
std::string two(int b) { return (b < 10 ? "0" : "") + std::to_string(b); }
int clog2(int n) { int b = 0; while ((1 << b) < n) ++b; return std::max(1, b); }

// ---------------------------------------------------------------- tables --
struct Tables {
    int banks, depth, width, n_fault, dmax, entries, fid_bits, weight_bits, vw_bits, slots,
        index_bits, pos_bits, info_bits, m, slot_bits, clusters, n_obs, round_bits;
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
        t.n_obs = man.at("circuit_stats").at("n_obs");
        t.fmt = man.at("mem_format");
        const auto& st = mem.at("fault_id_store").at("entry");
        t.entries = st.at("max_depth"); t.fid_bits = st.at("fault_id_bits");
        t.weight_bits = st.at("weight_bits");
        t.vw_bits = man.at("engine").at("quant").at("vw_bits");
        t.m = man.at("engine").at("max_bits_per_step");
        t.clusters = man.at("engine").at("max_clusters");   // C, cluster slots
        t.slot_bits = clog2(t.clusters);
        const auto& f2c = mem.at("fault_to_checks").at("entry");
        t.slots = f2c.at("slots"); t.index_bits = f2c.at("index_bits");
        t.pos_bits = mem.at("fault_positions").at("entry").at("slot_bits");
        t.info_bits = mem.at("fault_info").at("word_bits");
        t.round_bits = mem.at("fault_info").at("entry").at("round_bits");
        t.dmax = mem.at("available").at("word_bits");
        if (t.info_bits != t.n_obs + t.round_bits)
            throw std::runtime_error("fault_info width != n_obs + round_bits");
        return t;
    }
};

// ---------------------------------------------------------------- stream --
struct Stream {
    int width, banks, total_rounds, round_bits, n_shots;
    bool has_expected = false;
    int over_grow = -1, m = -1;
    std::vector<Bits> round_word;          // [shot * total_rounds + r]
    std::vector<uint32_t> exp_reject, exp_round;

    static Stream load(const std::string& dir, int shots_limit) {
        Stream s;
        std::ifstream mf(dir + "/manifest.json");
        if (!mf) throw std::runtime_error("cannot open " + dir + "/manifest.json");
        json man; mf >> man;
        s.width = man.at("width"); s.banks = man.at("banks");
        s.total_rounds = man.at("total_rounds"); s.round_bits = man.at("round_bits");
        s.n_shots = man.at("n_shots");
        const std::string fmt = man.at("mem_format");
        if (shots_limit > 0 && shots_limit < s.n_shots) s.n_shots = shots_limit;
        s.round_word = emu::load_mem(dir + "/stream_round_word.mem", s.width, fmt);
        if (int(s.round_word.size()) < s.n_shots * s.total_rounds)
            throw std::runtime_error("stream_round_word.mem is shorter than n_shots * total_rounds");
        s.round_word.resize(std::size_t(s.n_shots) * s.total_rounds);
        if (!man.at("expected").is_null()) {
            s.has_expected = true;
            s.over_grow = man.at("expected").at("over_grow"); s.m = man.at("expected").at("m");
            for (const Bits& b : emu::load_mem(dir + "/stream_expected_reject.mem", 1, fmt))
                s.exp_reject.push_back(to_u32(b));
            for (const Bits& b : emu::load_mem(dir + "/stream_expected_round.mem", s.round_bits + 1, fmt))
                s.exp_round.push_back(to_u32(b));
            if (int(s.exp_reject.size()) < s.n_shots || int(s.exp_round.size()) < s.n_shots)
                throw std::runtime_error("expected files are shorter than n_shots");
        }
        return s;
    }
};

// -------------------------------------------------------------- schedule --
struct Schedule {
    std::vector<int> gaps;   // gaps[r] = cycles between round r-1 and round r, r = 1..T-1
    std::vector<long> offset;   // offset[r] = push cycle of round r relative to round 0

    static Schedule make(int T, int period, const std::string& gaps_csv) {
        Schedule s;
        s.gaps.assign(T, 0);
        if (!gaps_csv.empty()) {
            std::stringstream ss(gaps_csv);
            std::string tok; int r = 1;
            while (std::getline(ss, tok, ',')) {
                if (r >= T) throw std::runtime_error("--gaps has more than total_rounds - 1 entries");
                s.gaps[r++] = std::stoi(tok);
            }
            if (r != T) throw std::runtime_error("--gaps needs exactly total_rounds - 1 entries");
        } else {
            for (int r = 1; r < T; ++r) s.gaps[r] = period;
        }
        for (int r = 1; r < T; ++r)
            if (s.gaps[r] < 1) throw std::runtime_error("every gap must be >= 1 cycle (one round per beat)");
        s.offset.assign(T, 0);
        for (int r = 1; r < T; ++r) s.offset[r] = s.offset[r - 1] + s.gaps[r];
        return s;
    }
};

// --------------------------------------------------------------- results --
struct ShotResult {
    int shot = 0;
    int accept = 0, reject = 0, stuck = 0, consumed = 0, arrived = 0;
    uint32_t n_logical = 0;
    long c_first = 0, c_last = 0, c_result = 0;
    int early = 0, aborted = 0;
    long reset_cycles = 0;
    int exp_reject = -1, exp_round = -1, verdict_match = -1, round_match = -1;
    // round deadlines: at the push of round r >= 1 the top must have caught up with every
    // round given so far (WAIT, consumed == arrived); a push in the result cycle is not checked
    int boundaries = 0, met = 0, first_missed = -1;
    long max_round_cycles = 0;   // longest push -> caught-up (or result) span
    long latency() const { return c_result - c_first; }
    long after_last() const { return c_result - c_last; }
};

json stats(std::vector<long> v) {
    if (v.empty()) return json{{"n", 0}};
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) { return v[std::size_t(p * double(v.size() - 1) + 0.5)]; };
    const double mean = double(std::accumulate(v.begin(), v.end(), 0.0)) / double(v.size());
    return json{{"n", v.size()}, {"mean", mean}, {"min", v.front()}, {"max", v.back()},
                {"p50", pct(0.5)}, {"p90", pct(0.9)}, {"p99", pct(0.99)}};
}

json group_stats(const std::vector<ShotResult>& rows, bool (*sel)(const ShotResult&)) {
    std::vector<long> lat, after, reset;
    for (const auto& r : rows) if (sel(r)) { lat.push_back(r.latency()); after.push_back(r.after_last()); reset.push_back(r.reset_cycles); }
    return json{{"latency", stats(lat)}, {"after_last", stats(after)}, {"reset_cycles", stats(reset)}};
}

// --------------------------------------------------------------- harness --
struct Harness {
    const Tables& t;
    const Stream& s;
    sc_clock clk;
    sc_signal<bool> rst, round_valid, round_first, round_last, round_fired;
    sc_signal<Bits> round_bits;
    sc_signal<uint32_t> over_grow_step;
    sc_signal<bool> result_valid, accept, reject, stuck;
    sc_signal<uint32_t> consumed_round, arrived_round, n_logical;
    emu::PGE dut;
    long cycle = 0;

    static emu::PGEParams params(const Tables& t, const Stream& s, int m, int stage2_steps, bool fifo_bypass, bool late_verdict, bool seed_reg) {
        emu::PGEParams p;
        emu::GrowParams& g = p.grow;
        g.width = t.width; g.banks = t.banks; g.dmax = t.dmax; g.entries = t.entries;
        g.n_fault = t.n_fault; g.fid_bits = t.fid_bits; g.weight_bits = t.weight_bits;
        g.vw_bits = t.vw_bits; g.m = m; g.slot_bits = t.slot_bits; g.clusters = t.clusters;
        g.checks_per_fault = t.slots; g.index_bits = t.index_bits; g.pos_bits = t.pos_bits;
        g.n_obs = t.n_obs; g.round_bits = t.round_bits; g.min_tree_stages = 0;
        g.rref_banks = t.banks; g.rref_depth = t.width / t.banks;
        g.stage2_steps = stage2_steps; g.fifo_bypass = fifo_bypass; g.late_verdict = late_verdict;
        p.total_rounds = s.total_rounds; p.og_bits = 8; p.take_mode = 1; p.seed_reg = seed_reg;
        return p;
    }

    Harness(const Tables& tb, const Stream& sb, int m, uint32_t over_grow, int stage2_steps, bool fifo_bypass, bool late_verdict, bool seed_reg)
        : t(tb), s(sb), clk("clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          dut("pge", params(tb, sb, m, stage2_steps, fifo_bypass, late_verdict, seed_reg)) {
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
        over_grow_step.write(over_grow);
        idle();
    }
    void settle() {
        for (int i = 0; i < 64 && sc_pending_activity_at_current_time(); ++i) sc_start(SC_ZERO_TIME);
    }
    void edge() { sc_start(10, SC_NS); }
    void idle() { rst.write(false); round_valid.write(false); round_first.write(false); round_last.write(false); }
    bool is_idle() { settle(); return dut.peek_state() == emu::PGE::S_IDLE; }

    // one cycle with the inputs as driven; returns true if the result showed
    bool run_cycle(ShotResult* r) {
        settle();
        bool seen = false;
        if (result_valid.read()) {
            if (r == nullptr) throw std::runtime_error("result with no shot in flight at cycle " + std::to_string(cycle));
            seen = true;
            r->accept = accept.read(); r->reject = reject.read(); r->stuck = stuck.read();
            r->consumed = int(consumed_round.read()); r->arrived = int(arrived_round.read());
            r->n_logical = n_logical.read(); r->c_result = cycle;
        }
        edge(); ++cycle; idle();
        return seen;
    }
    void drive_round(int shot, int r) {
        const Bits& word = s.round_word[std::size_t(shot) * s.total_rounds + r];
        round_valid.write(true); round_first.write(r == 0); round_last.write(r == s.total_rounds - 1);
        round_fired.write(word.any()); round_bits.write(word);
    }

    // wait for IDLE; returns the cycles spent
    long wait_idle(const char* what) {
        const long start = cycle;
        for (long n = 0; n < 1000000; ++n) {
            if (is_idle()) return cycle - start;
            run_cycle(nullptr);
        }
        throw std::runtime_error(std::string("top never returned to IDLE: ") + what);
    }

    ShotResult play_shot(int shot, const Schedule& sch) {
        const int T = s.total_rounds;
        ShotResult r; r.shot = shot;
        r.c_first = cycle; r.c_last = cycle + sch.offset[T - 1];
        int next = 0;          // next round to push
        bool seen = false;
        long busy_since = -1;  // push cycle of the oldest round not yet caught up
        while (!seen) {
            settle();
            const int st = dut.peek_state();
            const bool caught_up = st == emu::PGE::S_WAIT && dut.peek_consumed() == dut.peek_arrived();
            if (busy_since >= 0 && caught_up) {
                r.max_round_cycles = std::max(r.max_round_cycles, cycle - busy_since);
                busy_since = -1;
            }
            if (next < T && cycle == r.c_first + sch.offset[next]) {
                if (next >= 1 && st != emu::PGE::S_RESET) {
                    ++r.boundaries;
                    if (caught_up) ++r.met;
                    else if (r.first_missed < 0) r.first_missed = next;
                }
                if (next < T - 1 && busy_since < 0) busy_since = cycle;
                drive_round(shot, next); ++next;
            }
            else if (next >= T && cycle - r.c_last > 1000000)
                throw std::runtime_error("shot " + std::to_string(shot) + ": no result after 1000000 cycles");
            seen = run_cycle(&r);
        }
        if (busy_since >= 0) r.max_round_cycles = std::max(r.max_round_cycles, r.c_result - busy_since);
        r.early = next < T;
        if (r.early) {                       // abort: reset the top
            r.aborted = 1;
            rst.write(true); run_cycle(nullptr);   // one cycle of rst
        }
        r.reset_cycles = (cycle - r.c_result) + wait_idle("after a result");
        if (s.has_expected) {
            r.exp_reject = int(s.exp_reject[shot]); r.exp_round = int(s.exp_round[shot]);
            // stuck is a reject the model predicts too
            r.verdict_match = r.exp_reject ? (r.reject && !r.accept) : (r.accept && !r.reject);
            r.round_match = r.verdict_match && (!r.exp_reject || r.consumed == r.exp_round);
        }
        return r;
    }
};

std::string csv_header() {
    return "shot,accept,reject,stuck,consumed_round,arrived_round,n_logical,c_first,c_last,c_result,"
           "latency,after_last,early,aborted,reset_cycles,expected_reject,expected_round,verdict_match,round_match\n";
}
std::string csv_row(const ShotResult& r) {
    std::ostringstream o;
    o << r.shot << ',' << r.accept << ',' << r.reject << ',' << r.stuck << ',' << r.consumed << ',' << r.arrived
      << ',' << r.n_logical << ',' << r.c_first << ',' << r.c_last << ',' << r.c_result << ',' << r.latency()
      << ',' << r.after_last() << ',' << r.early << ',' << r.aborted << ',' << r.reset_cycles << ',' << r.exp_reject
      << ',' << r.exp_round << ',' << r.verdict_match << ',' << r.round_match << '\n';
    return o.str();
}

struct Args {
    std::string tables, stream, out, gaps;
    int period = 0, over_grow = -1, bps = 0, shots = 0, stage2_steps = 0;
    bool strict = false, no_fifo_bypass = false, late_verdict = false, seed_reg = false;
};

Args parse_args(int argc, char* argv[]) {
    Args a;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { if (++i >= argc) throw std::runtime_error(k + " needs a value"); return argv[i]; };
        if (k == "--out") a.out = val();
        else if (k == "--period") a.period = std::stoi(val());
        else if (k == "--gaps") a.gaps = val();
        else if (k == "--over-grow") a.over_grow = std::stoi(val());
        else if (k == "--bps") a.bps = std::stoi(val());
        else if (k == "--shots") a.shots = std::stoi(val());
        else if (k == "--stage2-steps") a.stage2_steps = std::stoi(val());
        else if (k == "--strict") a.strict = true;
        else if (k == "--no-fifo-bypass") a.no_fifo_bypass = true;
        else if (k == "--late-verdict") a.late_verdict = true;
        else if (k == "--seed-reg") a.seed_reg = true;
        else if (k.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + k);
        else pos.push_back(k);
    }
    if (pos.size() != 2 || a.out.empty() || (a.period <= 0 && a.gaps.empty()) || (a.period > 0 && !a.gaps.empty()))
        throw std::runtime_error("usage: pge_batch <table set dir> <stream dir> --out <dir> "
                                 "(--period N | --gaps g1,...) [--over-grow K] [--bps m] [--shots N] [--stage2-steps S] [--no-fifo-bypass] [--strict]");
    a.tables = pos[0]; a.stream = pos[1];
    return a;
}

}  // namespace

int sc_main(int argc, char* argv[]) {
    try {
        const Args a = parse_args(argc, argv);
        sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
        const Tables t = Tables::load(a.tables);
        const Stream s = Stream::load(a.stream, a.shots);
        if (t.width != s.width || t.banks != s.banks || t.round_bits != s.round_bits)
            throw std::runtime_error("stream was made for a different table set");
        const int m = a.bps > 0 ? a.bps : (s.has_expected ? s.m : t.m);
        const int over_grow = a.over_grow >= 0 ? a.over_grow : s.over_grow;
        if (over_grow < 0) throw std::runtime_error("--over-grow is required (the stream has no expected section)");
        if (s.has_expected && (m != s.m || over_grow != s.over_grow))
            std::cerr << "warning: m / over-grow differ from the stream's expected section; verdicts may mismatch\n";
        const Schedule sch = Schedule::make(s.total_rounds, a.period, a.gaps);
        std::cout << "tables " << a.tables << "\nstream " << a.stream << ": " << s.n_shots << " shots, "
                  << s.total_rounds << " rounds, W " << s.width << ", m " << m << ", over_grow " << over_grow
                  << ", gaps";
        for (int r = 1; r < s.total_rounds; ++r) std::cout << ' ' << sch.gaps[r];
        std::cout << "\n";

        Harness h(t, s, m, uint32_t(over_grow), a.stage2_steps, !a.no_fifo_bypass, a.late_verdict, a.seed_reg);
        h.rst.write(true); h.settle(); h.edge(); h.rst.write(false);
        h.wait_idle("after rst");

        std::vector<ShotResult> rows;
        rows.reserve(s.n_shots);
        for (int i = 0; i < s.n_shots; ++i) {
            rows.push_back(h.play_shot(i, sch));
            if ((i + 1) % 1000 == 0) std::cerr << "  " << (i + 1) << " / " << s.n_shots << " shots, cycle " << h.cycle << "\n";
        }

        // ---- write ----
        std::filesystem::create_directories(a.out);
        {
            std::ofstream f(a.out + "/shots.csv");
            f << csv_header();
            for (const auto& r : rows) f << csv_row(r);
        }
        {
            std::ofstream f(a.out + "/deadlines.csv");
            f << "shot,boundaries,met,first_missed,max_round_cycles\n";
            for (const auto& r : rows)
                f << r.shot << ',' << r.boundaries << ',' << r.met << ',' << r.first_missed << ','
                  << r.max_round_cycles << '\n';
        }
        int n_acc = 0, n_rej = 0, n_stuck = 0, n_early = 0, n_verdict_mm = 0, n_round_mm = 0;
        for (const auto& r : rows) {
            n_acc += r.accept; n_rej += r.reject; n_stuck += r.stuck; n_early += r.early;
            if (r.verdict_match == 0) ++n_verdict_mm;
            if (r.round_match == 0) ++n_round_mm;
        }
        json sum = {
            {"tables", a.tables}, {"stream", a.stream}, {"n_shots", s.n_shots}, {"total_rounds", s.total_rounds},
            {"m", m}, {"over_grow", over_grow}, {"clusters", t.clusters},
            {"gaps", std::vector<int>(sch.gaps.begin() + 1, sch.gaps.end())},
            {"accepted", n_acc}, {"rejected", n_rej}, {"stuck", n_stuck}, {"early", n_early},
            {"expected_available", s.has_expected},
            {"verdict_mismatches", s.has_expected ? json(n_verdict_mm) : json()},
            {"round_mismatches", s.has_expected ? json(n_round_mm) : json()},
            {"total_cycles", h.cycle},
            {"all", group_stats(rows, [](const ShotResult&) { return true; })},
            {"accepted_shots", group_stats(rows, [](const ShotResult& r) { return r.accept != 0; })},
            {"rejected_shots", group_stats(rows, [](const ShotResult& r) { return r.reject != 0; })},
        };
        if (a.stage2_steps > 0) sum["stage2_steps"] = a.stage2_steps;
        if (a.no_fifo_bypass) sum["fifo_bypass"] = false;
        if (a.late_verdict) sum["late_verdict"] = true;
        if (a.seed_reg) sum["seed_reg"] = true;
        {
            std::ofstream f(a.out + "/summary.json");
            f << sum.dump(1) << "\n";
        }
        std::cout << "shots " << s.n_shots << ": accepted " << n_acc << ", rejected " << n_rej << " (" << n_early
                  << " early), stuck " << n_stuck << ", cycles " << h.cycle;
        if (s.has_expected) std::cout << ", verdict mismatches " << n_verdict_mm << ", round mismatches " << n_round_mm;
        std::cout << "\nlatency mean " << sum["all"]["latency"]["mean"] << " max " << sum["all"]["latency"]["max"]
                  << "; after_last mean " << sum["all"]["after_last"]["mean"]
                  << "; reset mean " << sum["all"]["reset_cycles"]["mean"] << "\n";
        const bool ok = !(a.strict && s.has_expected && n_round_mm > 0);
        std::cout << (ok ? "PASS" : "FAIL") << "\n";
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "pge_batch: " << e.what() << "\n";
        return 2;
    }
}
