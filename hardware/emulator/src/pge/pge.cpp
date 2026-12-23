// pge.cpp - see pge.hpp.
#include "pge/pge.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "log.hpp"

namespace emu {

namespace {
// the lowest round r in [from, arrived) with needs[r]; -1 if none
int next_seed_round(const std::vector<uint8_t>& needs, uint32_t from, uint32_t arrived) {
    for (uint32_t r = from; r < arrived && r < needs.size(); ++r)
        if (needs[r]) return int(r);
    return -1;
}
}  // namespace

PGE::PGE(sc_core::sc_module_name nm, const PGEParams& p)
    : sc_core::sc_module(nm),
      p_(p), clusters_(clusters_of(p.grow)), width_(p.grow.width),
      grow_("grow", p.grow), gap_("gap"),
      words_("words", p.total_rounds), needs_seed_("needs_seed", p.total_rounds),
      active_("active", clusters_), paused_("paused", clusters_),
      stored_valid_("stored_valid", clusters_), finished_("finished", clusters_),
      budget_set_("budget_set", clusters_),
      unpause_round_("unpause_round", clusters_), budget_("budget", clusters_) {
    if (p.take_mode < 1 || p.take_mode > 3)
        throw std::invalid_argument("PGE: take_mode must be 1, 2 or 3");
    if (p.total_rounds < 1)
        throw std::invalid_argument("PGE: total_rounds must be >= 1");

    // --- grow ---
    grow_.clk(clk); grow_.rst(rst); grow_.shot_reset(grow_shot_reset_);
    grow_.seed_valid(grow_seed_valid_); grow_.seed_check(grow_seed_check_); grow_.seed_slot(grow_seed_slot_);
    grow_.start(grow_start_); grow_.start_slot(grow_start_slot_);
    grow_.current_round(grow_current_round_); grow_.syndrome(grow_syndrome_);
    grow_.prev_cluster_valid(grow_prev_valid_);
    for (int c = 0; c < clusters_; ++c) {
        grow_.paused[c](paused_[c]);
        grow_.unpause_round[c](unpause_round_[c]);
    }
    grow_.busy(grow_busy_); grow_.owned_checks(grow_owned_checks_);
    grow_.done(grow_done_); grow_.cluster_valid(grow_cluster_valid_);
    grow_.n_logical(grow_n_logical_); grow_.merged_clusters(grow_merged_);
    grow_.pause_req(grow_pause_req_); grow_.pause_round(grow_pause_round_);
    grow_.stuck(grow_stuck_);

    // --- gap check ---
    gap_.n_logical(grow_n_logical_);
    gap_.reject(gap_reject_);

    SC_METHOD(comb);
    sensitive << state_ << consumed_ << arrived_ << grow_owned_checks_ << grow_busy_
              << next_slot_ << g_ << start_r_ << syndrome_ << shot_reset_r_ << seed_pending_
              << result_valid_r_ << accept_r_ << reject_r_ << stuck_r_
              << consumed_r_ << arrived_r_ << result_n_logical_r_;
    for (int r = 0; r < p_.total_rounds; ++r) sensitive << words_[r] << needs_seed_[r];
    for (int c = 0; c < clusters_; ++c) sensitive << stored_valid_[c];

    SC_METHOD(tick);
    sensitive << clk.pos();
}

void PGE::load_bank(int b, const std::string& base_path, const std::string& fault_path,
                    const std::string& weight_path, const std::string& available_path,
                    const std::string& fmt) {
    grow_.load_bank(b, base_path, fault_path, weight_path, available_path, fmt);
}

void PGE::load_fault_tables(const std::string& checks_path, const std::string& positions_path,
                            const std::string& info_path, const std::string& fmt) {
    grow_.load_fault_tables(checks_path, positions_path, info_path, fmt);
}

void PGE::load_has_available_image(const std::string& path, const std::string& fmt) {
    grow_.load_has_available_image(path, fmt);
}

// The seed this cycle would issue: in SEED from the round being seeded, in
// IDLE / WAIT from the round being consumed now.  Nothing while Grow is busy.
PGE::SeedNow PGE::seed_now() const {
    SeedNow s;
    if (grow_busy_.read()) return s;
    const int st = state_.read();
    if (p_.seed_reg) {                   // from the register, in SEED only
        if (st != S_SEED) return s;
        const Bits& pend = seed_pending_.read();
        if (pend.size() != std::size_t(width_)) return s;
        int first = -1, count = 0;
        for (int i = 0; i < width_; ++i)
            if (pend[i]) { if (first < 0) first = i; ++count; }
        if (first < 0) return s;
        s.valid = true; s.check = uint32_t(first); s.last_of_round = (count == 1);
        return s;
    }
    int r = -1;
    if (st == S_SEED) {
        if (consumed_.read() > 0) r = int(consumed_.read()) - 1;
    } else if (st == S_IDLE || st == S_WAIT) {
        std::vector<uint8_t> needs(p_.total_rounds);
        for (int i = 0; i < p_.total_rounds; ++i) needs[i] = needs_seed_[i].read();
        r = next_seed_round(needs, consumed_.read(), arrived_.read());
    }
    if (r < 0) return s;
    const Bits& w     = words_[r].read();
    const Bits& owned = grow_owned_checks_.read();
    int first = -1, count = 0;
    for (int i = 0; i < width_; ++i)
        if (w[i] && !owned[i]) { if (first < 0) first = i; ++count; }
    if (first < 0) return s;
    s.valid = true; s.check = uint32_t(first); s.last_of_round = (count == 1);
    return s;
}

void PGE::comb() {
    const SeedNow s = seed_now();
    // a seed with no free slot is a stuck result, never a seed
    grow_seed_valid_.write(s.valid && next_slot_.read() < uint32_t(clusters_));
    grow_seed_check_.write(s.valid ? s.check : 0);
    grow_seed_slot_.write(s.valid ? next_slot_.read() : 0);

    // Grow latches these with start; no gating on the wide buses
    grow_start_.write(start_r_.read());
    grow_start_slot_.write(g_.read());
    grow_current_round_.write(consumed_.read() > 0 ? consumed_.read() - 1 : 0);
    grow_syndrome_.write(syndrome_.read());
    grow_prev_valid_.write(stored_valid_[g_.read()].read());
    grow_shot_reset_.write(shot_reset_r_.read());

    const bool rv = result_valid_r_.read();
    result_valid.write(rv);
    accept.write(rv && accept_r_.read());
    reject.write(rv && reject_r_.read());
    stuck.write(rv && stuck_r_.read());
    consumed_round.write(rv ? consumed_r_.read() : 0);
    arrived_round.write(rv ? arrived_r_.read() : 0);
    n_logical.write(rv ? result_n_logical_r_.read() : 0);
}

void PGE::tick() {
    const int C = clusters_, T = p_.total_rounds;

    if (rst.read()) {
        state_ = S_RESET;
        for (int r = 0; r < T; ++r) needs_seed_[r] = false;
        arrived_ = 0; consumed_ = 0; shot_open_ = false; last_seen_ = false; discarding_ = false;
        for (int c = 0; c < C; ++c) {
            active_[c] = false; paused_[c] = false; stored_valid_[c] = false; finished_[c] = false;
            budget_set_[c] = false; unpause_round_[c] = 0; budget_[c] = 0;
        }
        syndrome_ = Bits(width_); next_slot_ = 0; g_ = 0; g_valid_ = false;
        start_r_ = false; shot_reset_r_ = false; n_logical_r_ = 0;
        result_valid_r_ = false; accept_r_ = false; reject_r_ = false; stuck_r_ = false;
        consumed_r_ = 0; arrived_r_ = 0; result_n_logical_r_ = 0;
        return;
    }

    // --- current values, updated in place below ---
    int      state = state_.read();
    uint32_t arrived = arrived_.read(), consumed = consumed_.read();
    bool     shot_open = shot_open_.read(), last_seen = last_seen_.read(), discarding = discarding_.read();
    std::vector<uint8_t> needs(T);
    for (int r = 0; r < T; ++r) needs[r] = needs_seed_[r].read();
    std::vector<uint8_t>  active(C), paused(C), stored(C), finished(C), bset(C);
    std::vector<uint32_t> unp(C), bud(C);
    for (int c = 0; c < C; ++c) {
        active[c] = active_[c].read(); paused[c] = paused_[c].read(); stored[c] = stored_valid_[c].read();
        finished[c] = finished_[c].read(); bset[c] = budget_set_[c].read();
        unp[c] = unpause_round_[c].read(); bud[c] = budget_[c].read();
    }
    Bits     syn = syndrome_.read();
    Bits     pend = seed_pending_.read();
    if (pend.size() != std::size_t(width_)) pend = Bits(width_);
    uint32_t next_slot = next_slot_.read(), g = g_.read(), nl = n_logical_r_.read();
    bool     g_valid = g_valid_.read();
    bool     start = false, shot_reset = false, result = false, acc = false, rej = false, stk = false;
    uint32_t res_consumed = 0, res_arrived = 0, res_nl = 0;

    const SeedNow s = seed_now();
    const bool rounds_pending = arrived > consumed;

    // --- the operations ---
    auto eligible = [&](int c) { return active[c] && !paused[c] && !finished[c]; };
    auto any_eligible = [&]() {
        for (int c = 0; c < C; ++c) if (eligible(c)) return true;
        return false;
    };
    // the lowest eligible slot above g (while a pass runs), else the lowest
    // eligible; -1 if none
    auto pick = [&]() -> int {
        if (g_valid)
            for (int c = int(g) + 1; c < C; ++c) if (eligible(c)) return c;
        for (int c = 0; c < C; ++c) if (eligible(c)) return c;
        return -1;
    };
    auto consume = [&]() {
        if (p_.take_mode != 3) g_valid = false;   // a new loop / pass starts at the lowest slot
        const int r = next_seed_round(needs, consumed, arrived);
        if (r >= 0) {
            consumed = uint32_t(r) + 1;
            const Bits& w = words_[r].read();
            for (int i = 0; i < width_; ++i) if (w[i]) syn[i] = 1;
            if (p_.seed_reg) {           // this round's seeds, from the next cycle on
                const Bits& owned = grow_owned_checks_.read();
                for (int i = 0; i < width_; ++i) pend[i] = w[i] && !owned[i];
            }
        } else {
            consumed = arrived;
        }
        for (int c = 0; c < C; ++c) if (paused[c] && unp[c] < consumed) paused[c] = 0;
    };
    auto accept_now = [&]() { return last_seen && consumed == arrived && !any_eligible(); };
    auto do_start = [&]() {
        g = uint32_t(pick());
        g_valid = true;
        start = true;
        state = S_GROW;
    };
    auto do_result = [&](bool accepted) {
        result = true; acc = accepted; rej = !accepted;
        res_consumed = consumed; res_arrived = arrived; res_nl = nl;
        shot_reset = true;
        state = S_RESET;
        // everything of the shot clears at this edge
        for (int c = 0; c < C; ++c) {
            active[c] = 0; paused[c] = 0; stored[c] = 0; finished[c] = 0; bset[c] = 0;
            unp[c] = 0; bud[c] = 0;
        }
        for (int r = 0; r < T; ++r) needs[r] = 0;
        syn = Bits(width_); next_slot = 0; g = 0; g_valid = false; nl = 0;
        consumed = 0; arrived = 0; last_seen = false;
        discarding = shot_open;   // the rest of a shot still arriving is ignored
    };
    auto seed_issue = [&]() -> bool {   // false: no free slot, the shot ends as stuck now
        if (!s.valid) return true;
        if (next_slot >= uint32_t(C)) { stk = true; do_result(false); return false; }
        if (p_.seed_reg) pend[s.check] = 0;
        active[next_slot] = 1; paused[next_slot] = 0; stored[next_slot] = 0;
        finished[next_slot] = 0; bset[next_slot] = 0;
        next_slot += 1;
        return true;
    };
    // after consuming: start the next eligible slot, or accept, or wait
    auto after_consume = [&]() {
        if (pick() >= 0)         do_start();
        else if (accept_now())   do_result(true);
        else                     state = S_WAIT;
    };

    // --- the state machine ---
    switch (state) {
    case S_IDLE:
    case S_WAIT:
        if (rounds_pending) {
            const bool needs_any = next_seed_round(needs, consumed, arrived) >= 0;
            consume();
            if (needs_any && p_.seed_reg) {
                state = S_SEED;             // seeds from the next cycle on
            } else if (needs_any) {
                if (!seed_issue()) break;   // the first seed of that round, this cycle
                state = S_SEED;
                // a single-seed round with nothing more to seed: finish it now
                if (s.valid && s.last_of_round && next_seed_round(needs, consumed, arrived) < 0) {
                    consume();           // the rest: wakes only
                    after_consume();
                }
            } else {
                after_consume();     // start, accept, or WAIT for more rounds
            }
        }
        break;

    case S_SEED:
        if (!seed_issue()) break;
        if (!s.valid || s.last_of_round) {              // this round is done after this cycle
            if (next_seed_round(needs, consumed, arrived) >= 0) consume();   // the next round to seed
            else { consume(); after_consume(); }         // the rest: wakes only
        }
        break;

    case S_GROW:
        if (grow_done_.read()) {
            // the slot update
            const bool cv = grow_cluster_valid_.read();
            stored[g] = cv;
            if (!cv)             bset[g] = 0;
            else if (!bset[g])   { bset[g] = 1; bud[g] = over_grow_step.read(); }
            else if (bud[g] > 0) bud[g] -= 1;
            finished[g] = cv && bset[g] && bud[g] == 0;
            if (grow_pause_req_.read()) { paused[g] = 1; unp[g] = grow_pause_round_.read(); }
            const Bits& merged = grow_merged_.read();
            for (int c = 0; c < C; ++c)
                if (merged[c]) { active[c] = 0; paused[c] = 0; }   // the paused bus lists live slots only
            nl = grow_n_logical_.read();

            if (gap_reject_.read() || grow_stuck_.read()) {
                stk = grow_stuck_.read();
                do_result(false);
                break;
            }
            bool above = false;
            for (int c = int(g) + 1; c < C; ++c) if (eligible(c)) { above = true; break; }
            const bool go_seed = rounds_pending &&
                (p_.take_mode == 3 || (p_.take_mode == 2 && !above) ||
                 (p_.take_mode == 1 && !any_eligible()));
            if (go_seed) {
                const bool needs_any = next_seed_round(needs, consumed, arrived) >= 0;
                consume();
                if (needs_any) { state = S_SEED; break; }   // seeds from the next cycle on
            }
            after_consume();
        }
        break;

    case S_RESET:
        if (!shot_reset_r_.read() && !grow_busy_.read()) state = S_IDLE;
        break;
    }

    // --- push (after the result: a round landing on the result's edge is dropped) ---
    if (round_valid.read()) {
        const bool first = round_first.read(), last = round_last.read();
        if (first && shot_open)  log_error(name(), "round_first while a shot is open");
        if (!first && !shot_open) log_error(name(), "round with no shot open");
        if (round_fired.read() != round_bits.read().any())
            log_error(name(), "round_fired disagrees with round_bits");
        const bool drop = discarding;
        if (!drop) {
            if (arrived >= uint32_t(T)) {
                log_error(name(), "round buffer full");
            } else {
                words_[arrived] = round_bits.read();
                needs[arrived] = round_fired.read();
                arrived += 1;
            }
        }
        if (first) shot_open = true;
        if (last) {
            shot_open = false; discarding = false;
            if (!drop) last_seen = true;
        }
    }

    // --- write back ---
    state_ = state;
    for (int r = 0; r < T; ++r) needs_seed_[r] = needs[r] != 0;
    arrived_ = arrived; consumed_ = consumed;
    shot_open_ = shot_open; last_seen_ = last_seen; discarding_ = discarding;
    for (int c = 0; c < C; ++c) {
        active_[c] = active[c] != 0; paused_[c] = paused[c] != 0; stored_valid_[c] = stored[c] != 0;
        finished_[c] = finished[c] != 0; budget_set_[c] = bset[c] != 0;
        unpause_round_[c] = unp[c]; budget_[c] = bud[c];
    }
    seed_pending_ = pend;
    syndrome_ = syn; next_slot_ = next_slot; g_ = g; g_valid_ = g_valid; n_logical_r_ = nl;
    start_r_ = start; shot_reset_r_ = shot_reset;
    result_valid_r_ = result;
    if (result) {
        accept_r_ = acc; reject_r_ = rej; stuck_r_ = stk;
        consumed_r_ = res_consumed; arrived_r_ = res_arrived; result_n_logical_r_ = res_nl;
    }
}

}  // namespace emu
