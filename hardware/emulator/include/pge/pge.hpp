// pge.hpp - the PGE top: one shot at a time, rounds in, accept / reject out.
//
// Grow (tables, scan, fault check, RREF) and GapCheck plus the round buffer,
// the per-slot registers (active, paused, unpause_round, stored_valid,
// finished, over-grow budget; eligible = active && !paused && !finished) and
// the state machine IDLE / SEED / WAIT / GROW / RESET.  Golden model:
// ClusteringJITGlobalHardware under drivers/sync.run_sync (feed_round = wake +
// seed, _run_outer_loop = passes over the eligible clusters in slot order,
// compute_gap('binary') after every step).
//
// Rounds: one beat per round, in order (round_valid, round_first, round_last,
// round_fired, round_bits[W] in pi space), no ready: the buffer holds
// total_rounds words indexed by round number and never overflows; the rounds
// after an early result are ignored until round_last.  Consuming a round ORs
// its word into the syndrome and wakes the slots with unpause_round <
// consumed; rounds that fired nothing cost no cycle.  Seeds: one per cycle,
// the lowest unowned fired check of the round being consumed, slot =
// next_slot; no free slot = result reject + stuck.  Steps: start_slot g = the
// lowest eligible slot above the last stepped one, else the lowest eligible
// (take_mode 1 = the model: a new pass only when nothing is eligible; 2 / 3
// hardware-only, not covered by vectors).  At done: stored_valid, the
// over-grow budget (over_grow_step more steps once valid, finished when used
// up), pauses, merged slots deactivated; reject (GapCheck) or stuck ends the
// shot; accept = last round seen, all consumed, nothing eligible.  Result:
// one registered cycle (result_valid, accept / reject, stuck, consumed_round,
// arrived_round, n_logical), then every register clears and shot_reset
// pulses (Grow's walk and engine reset); RESET waits for Grow's busy to drop.
//
// Cycle costs beyond seeds and steps: one from done to the next start or
// seed, one from the decision to shot_reset, one from busy low to IDLE, one
// from a push to its consume.  Simulation errors: a push into a full buffer,
// round_first while a shot is open, a round with no shot open, round_fired !=
// |round_bits.
#pragma once

#include <systemc>

#include <cstdint>
#include <string>

#include "pge/gap_check.hpp"
#include "pge/grow.hpp"
#include "signals.hpp"

namespace emu {

struct PGEParams {
    GrowParams grow;
    int total_rounds = 8;     // round buffer depth = rounds per shot
    int og_bits = 8;          // overgrow budget width (RTL parity; the model's over_grow_step)
    int take_mode = 1;        // 1 after the loop (model), 2 after a pass, 3 after a step
    // Seeds issue from a register (seed_pending) loaded in the take cycle, from
    // the next cycle on: one cycle more per seeding burst starting in IDLE / WAIT.
    bool seed_reg = false;
};

SC_MODULE(PGE) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    // rounds, one per beat in order
    sc_core::sc_in<bool>     round_valid;
    sc_core::sc_in<bool>     round_first;
    sc_core::sc_in<bool>     round_last;
    sc_core::sc_in<bool>     round_fired;
    sc_core::sc_in<Bits>     round_bits;          // [width]
    sc_core::sc_in<uint32_t> over_grow_step;      // static

    // result, one cycle, 0 otherwise
    sc_core::sc_out<bool>     result_valid;
    sc_core::sc_out<bool>     accept;
    sc_core::sc_out<bool>     reject;
    sc_core::sc_out<bool>     stuck;
    sc_core::sc_out<uint32_t> consumed_round;
    sc_core::sc_out<uint32_t> arrived_round;
    sc_core::sc_out<uint32_t> n_logical;

    PGE(sc_core::sc_module_name nm, const PGEParams& p);

    // config-time init: forwarded to Grow
    void load_bank(int b, const std::string& base_path, const std::string& fault_path,
                   const std::string& weight_path, const std::string& available_path,
                   const std::string& fmt);
    void load_fault_tables(const std::string& checks_path, const std::string& positions_path,
                           const std::string& info_path, const std::string& fmt);
    void load_has_available_image(const std::string& path, const std::string& fmt);

    const PGEParams& params() const { return p_; }

    // tests and debug only
    enum State { S_IDLE = 0, S_SEED = 1, S_WAIT = 2, S_GROW = 3, S_RESET = 4 };
    const Grow& grow() const { return grow_; }
    int      peek_state() const { return state_.read(); }
    uint32_t peek_consumed() const { return consumed_.read(); }
    uint32_t peek_arrived() const { return arrived_.read(); }
    uint32_t peek_next_slot() const { return next_slot_.read(); }
    bool     peek_active(int c) const { return active_[c].read(); }
    bool     peek_paused(int c) const { return paused_[c].read(); }
    bool     peek_finished(int c) const { return finished_[c].read(); }
    uint32_t peek_budget(int c) const { return budget_set_[c].read() ? budget_[c].read() : ~0u; }
    // Grow's inputs as the top drives them this cycle (the op stream of the test)
    bool     peek_seed_valid() const { return grow_seed_valid_.read(); }
    uint32_t peek_seed_check() const { return grow_seed_check_.read(); }
    uint32_t peek_seed_slot() const { return grow_seed_slot_.read(); }
    bool     peek_start() const { return start_r_.read(); }

  private:
    void comb();   // Grow's seed / start / shot_reset inputs and the outputs
    void tick();   // push, consume, the state machine, the slot update, the result

    // the seed of this cycle (shared by comb and tick so both see one decision)
    struct SeedNow { bool valid = false; uint32_t check = 0; bool last_of_round = false; };
    SeedNow seed_now() const;

    const PGEParams p_;
    const int clusters_, width_;

    Grow     grow_;
    GapCheck gap_;

    // --- registers ---
    sc_core::sc_signal<int> state_;

    // round buffer
    sc_core::sc_vector<sc_core::sc_signal<Bits>> words_;        // [total_rounds][width]
    sc_core::sc_vector<sc_core::sc_signal<bool>> needs_seed_;   // [total_rounds]
    sc_core::sc_signal<uint32_t> arrived_, consumed_;
    sc_core::sc_signal<bool>     shot_open_, last_seen_, discarding_;

    // per slot
    sc_core::sc_vector<sc_core::sc_signal<bool>>     active_, paused_, stored_valid_, finished_, budget_set_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> unpause_round_, budget_;

    // shared
    sc_core::sc_signal<Bits>     syndrome_;        // [width]
    sc_core::sc_signal<Bits>     seed_pending_;    // [width] seed_reg: checks of the round being seeded, not yet seeded
    sc_core::sc_signal<uint32_t> next_slot_, g_;
    sc_core::sc_signal<bool>     g_valid_;         // g points into a running pass
    sc_core::sc_signal<bool>     start_r_;         // one-cycle pulse
    sc_core::sc_signal<bool>     shot_reset_r_;    // one-cycle pulse
    sc_core::sc_signal<uint32_t> n_logical_r_;
    // result registers
    sc_core::sc_signal<bool>     result_valid_r_, accept_r_, reject_r_, stuck_r_;
    sc_core::sc_signal<uint32_t> consumed_r_, arrived_r_, result_n_logical_r_;

    // --- wires to Grow (named by destination.port) ---
    sc_core::sc_signal<bool>     grow_seed_valid_, grow_start_, grow_prev_valid_, grow_shot_reset_;
    sc_core::sc_signal<uint32_t> grow_seed_check_, grow_seed_slot_, grow_start_slot_, grow_current_round_;
    sc_core::sc_signal<Bits>     grow_syndrome_;
    // --- wires from Grow / GapCheck ---
    sc_core::sc_signal<bool>     grow_busy_, grow_done_, grow_cluster_valid_, grow_pause_req_, grow_stuck_;
    sc_core::sc_signal<Bits>     grow_owned_checks_, grow_merged_;
    sc_core::sc_signal<uint32_t> grow_n_logical_, grow_pause_round_;
    sc_core::sc_signal<bool>     gap_reject_;
};

}  // namespace emu
