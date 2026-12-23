// PGE.sv - the PGE top: one shot at a time, rounds in, accept / reject out.
// SystemC twin: emulator/include/pge/pge.hpp (the design description).
//
// Contents: u_grow, u_gap, the round buffer (TOTAL_ROUNDS words indexed by
// round, no ready), the per-slot registers (active, paused, unpause_round,
// stored_valid, finished, budget_set, budget; eligible = active & ~paused &
// ~finished) and the state machine IDLE / SEED / WAIT / GROW / RESET.
// Rounds arrive one beat each, in order; consuming a round ORs its word into
// syndrome and wakes the slots with unpause_round < consumed; seeds issue one
// per cycle (lowest unowned fired check, slot = next_slot; next_slot == C is
// a reject + stuck result); start is a register pulse the cycle after the
// decision, g = the lowest eligible slot (above the last stepped one while a
// pass runs); done updates slot g and deactivates the merged partners.  The
// result is registered for one cycle (accept / reject, stuck, consumed_round,
// arrived_round, n_logical); everything of the shot clears at that edge,
// shot_reset pulses, the rest of a shot still arriving is discarded.  Every
// register has a *_n next value computed in one always_comb in the order of
// the SystemC tick.  Simulation errors: a push into a full buffer; round_first
// while a shot is open; a round with no shot open; round_fired != |round_bits.
`timescale 1ns / 1ps
module PGE #(
    parameter int WIDTH            = 256,
    parameter int BANKS            = 16,
    parameter int DMAX             = 35,
    parameter int ENTRIES          = 531,
    parameter int N_FAULT          = 2232,
    parameter int FID_W            = 12,
    parameter int W_W              = 16,
    parameter int VW_W             = 16,
    parameter int M                = 4,
    parameter int SLOT_W           = 6,
    parameter int CHECKS_PER_FAULT = 6,
    parameter int INDEX_W          = 8,
    parameter int POS_W            = 6,
    parameter int N_OBS            = 1,
    parameter int ROUND_W          = 8,
    parameter int TREE_STAGES      = 0,
    parameter int RREF_BANKS       = 16,
    parameter int RREF_DEPTH       = 16,
    parameter int STAGE2_STEPS     = 0,     // RREF classify steps per cycle; 0 = M
    parameter bit FIFO_BYPASS      = 1'b1,  // RREF input FIFO same-cycle pass-through
    parameter bit LATE_VERDICT     = 1'b0,  // RREF verdict one cycle after the pivots
    // seeds issue from a register loaded at the take (from the next cycle on)
    parameter bit SEED_REG         = 1'b0,
    parameter int TOTAL_ROUNDS     = 8,     // round buffer depth = rounds per shot
    parameter int OG_W             = 8,     // overgrow budget width
    parameter int TAKE_MODE        = 1,     // 1 after the loop (model), 2 after a pass, 3 after a step
    parameter     MEM_DIR          = "",
    parameter int C      = 1 << SLOT_W,     // cluster slots (max_clusters), <= 1 << SLOT_W
    parameter int RCNT_W = $clog2(TOTAL_ROUNDS + 1)
) (
    input  logic clk,
    input  logic rst,                        // asynchronous, active high

    // rounds, one per beat in order
    input  logic             round_valid,
    input  logic             round_first,
    input  logic             round_last,
    input  logic             round_fired,
    input  logic [WIDTH-1:0] round_bits,
    input  logic [OG_W-1:0]  over_grow_step,  // static

    // result, one cycle, 0 otherwise
    output logic              result_valid,
    output logic              accept,
    output logic              reject,
    output logic              stuck,
    output logic [RCNT_W-1:0] consumed_round,
    output logic [RCNT_W-1:0] arrived_round,
    output logic [31:0]       n_logical
);

    // registers and their next values
    typedef enum logic [2:0] { S_IDLE, S_SEED, S_WAIT, S_GROW, S_RESET } state_t;
    state_t state, state_n;

    // round buffer
    logic [TOTAL_ROUNDS-1:0][WIDTH-1:0] words;
    logic [TOTAL_ROUNDS-1:0]            needs_seed, needs_seed_n;
    logic [RCNT_W-1:0]                  arrived, consumed, arrived_n, consumed_n;
    logic                               shot_open, last_seen, discarding;
    logic                               shot_open_n, last_seen_n, discarding_n;
    logic                               words_we;
    logic [RCNT_W-1:0]                  words_waddr;

    // per slot
    logic [C-1:0]              active, paused, stored_valid, finished, budget_set;
    logic [C-1:0]              active_n, paused_n, stored_valid_n, finished_n, budget_set_n;
    logic [C-1:0][ROUND_W-1:0] unpause_round, unpause_round_n;
    logic [C-1:0][OG_W-1:0]    budget, budget_n;

    // shared
    logic [WIDTH-1:0]  syndrome, syndrome_n;
    logic [SLOT_W:0]   next_slot, next_slot_n;   // one bit wider: == C means every slot used
    logic [SLOT_W-1:0] g, g_n;
    logic              g_valid, g_valid_n;      // g points into a running pass
    logic              start_r, start_n;        // one-cycle pulse
    logic              shot_reset_r, shot_reset_n;
    logic [31:0]       n_logical_r, n_logical_n;
    // result registers
    logic              result_valid_r, accept_r, reject_r, stuck_r;
    logic              result_n, accept_n, reject_n, stuck_n;
    logic [RCNT_W-1:0] consumed_r, arrived_r, res_consumed_n, res_arrived_n;
    logic [31:0]       result_n_logical_r, res_n_logical_n;

    // wires to / from the submodules
    logic               grow_seed_valid;
    logic [INDEX_W-1:0] grow_seed_check;
    logic [SLOT_W-1:0]  grow_seed_slot;
    logic [ROUND_W-1:0] grow_current_round;
    logic               grow_prev_valid;
    logic               grow_busy, grow_done, grow_cluster_valid, grow_pause_req, grow_stuck;
    logic [WIDTH-1:0]   grow_owned_checks;
    logic [C-1:0]       grow_merged;
    logic [31:0]        grow_n_logical;
    logic [ROUND_W-1:0] grow_pause_round;
    logic               gap_reject;

    Grow #(.WIDTH(WIDTH), .BANKS(BANKS), .DMAX(DMAX), .ENTRIES(ENTRIES), .N_FAULT(N_FAULT),
           .FID_W(FID_W), .W_W(W_W), .VW_W(VW_W), .M(M), .SLOT_W(SLOT_W),
           .CHECKS_PER_FAULT(CHECKS_PER_FAULT), .INDEX_W(INDEX_W), .POS_W(POS_W),
           .N_OBS(N_OBS), .ROUND_W(ROUND_W), .TREE_STAGES(TREE_STAGES),
           .RREF_BANKS(RREF_BANKS), .RREF_DEPTH(RREF_DEPTH), .STAGE2_STEPS(STAGE2_STEPS),
           .FIFO_BYPASS(FIFO_BYPASS), .LATE_VERDICT(LATE_VERDICT), .MEM_DIR(MEM_DIR), .C(C)) u_grow (
        .clk(clk), .rst(rst), .shot_reset(shot_reset_r),
        .seed_valid(grow_seed_valid), .seed_check(grow_seed_check), .seed_slot(grow_seed_slot),
        .start(start_r), .start_slot(g), .current_round(grow_current_round),
        .syndrome(syndrome), .prev_cluster_valid(grow_prev_valid),
        .paused(paused), .unpause_round(unpause_round),
        .busy(grow_busy), .owned_checks(grow_owned_checks),
        .done(grow_done), .cluster_valid(grow_cluster_valid), .n_logical(grow_n_logical),
        .merged_clusters(grow_merged), .pause_req(grow_pause_req),
        .pause_round(grow_pause_round), .stuck(grow_stuck));

    GapCheck #(.NL_W(32)) u_gap (.n_logical(grow_n_logical), .reject(gap_reject));

    // combinational: the pending rounds and the seed of this cycle
    logic [TOTAL_ROUNDS-1:0] pending;        // needs seeding, consumed <= r < arrived
    logic                    needs_any, more_any, rounds_pending;
    logic [RCNT_W-1:0]       seed_round;     // the lowest pending round
    always_comb begin
        for (int r = 0; r < TOTAL_ROUNDS; r++)
            pending[r] = needs_seed[r] && (r >= int'(consumed)) && (r < int'(arrived));
        seed_round = '0;
        for (int r = TOTAL_ROUNDS - 1; r >= 0; r--) if (pending[r]) seed_round = RCNT_W'(r);
    end
    assign needs_any      = |pending;
    assign more_any       = |(pending & ~(TOTAL_ROUNDS'(1) << seed_round));   // another round to seed
    assign rounds_pending = arrived > consumed;

    // the round being seeded: consumed - 1 in SEED, the round taken in this cycle in IDLE / WAIT
    logic               seeding_state;
    logic [RCNT_W-1:0]  seed_src;
    logic [WIDTH-1:0]   seed_mask, seed_low, seed_rest;
    logic               seed_valid, last_of_round, round_done;
    logic [INDEX_W-1:0] seed_check;
    logic [WIDTH-1:0]   seed_pending;      // SEED_REG: the round being seeded, checks not yet seeded
    assign seeding_state = (state == S_SEED) |
                           (!SEED_REG & ((state == S_IDLE) | (state == S_WAIT)) & needs_any);
    assign seed_src      = (state == S_SEED) ? consumed - 1'b1 : seed_round;
    assign seed_mask     = SEED_REG ? ((state == S_SEED) ? seed_pending : '0)
                         : (seed_src < TOTAL_ROUNDS) ? (words[seed_src] & ~grow_owned_checks) : '0;
    LowestSetBitChunked #(.WIDTH(WIDTH), .CHUNK(32)) u_seed_low (.vec(seed_mask), .low(seed_low));
    assign seed_rest     = seed_mask & ~seed_low;
    assign seed_valid    = seeding_state & ~grow_busy & (|seed_mask);
    assign last_of_round = ~|seed_rest;
    // the round being seeded is done after this cycle (nothing left, or this is its last seed)
    assign round_done    = (state == S_SEED) & ~grow_busy & (~|seed_mask | last_of_round);
    always_comb begin
        seed_check = '0;
        for (int i = 0; i < WIDTH; i++) if (seed_low[i]) seed_check = seed_check | INDEX_W'(i);
    end

    // a seed with no free slot is a stuck result, never a seed
    logic seed_full;
    assign seed_full          = seed_valid & (next_slot == (SLOT_W + 1)'(C));
    assign grow_seed_valid    = seed_valid & ~seed_full;
    assign grow_seed_check    = grow_seed_valid ? seed_check : '0;
    assign grow_seed_slot     = grow_seed_valid ? next_slot[SLOT_W-1:0] : '0;
    assign grow_current_round = (consumed != '0) ? ROUND_W'(consumed - 1'b1) : '0;
    assign grow_prev_valid    = stored_valid[g];

    // combinational: the next values, in the order of the SystemC tick
    logic [C-1:0] above_mask;                    // slot c > g
    always_comb for (int c = 0; c < C; c++) above_mask[c] = (c > int'(g));

    // the decision's slot sets, side by side
    // The eligible set without a take (e_pre) and after a take (e_take) and
    // their picks, computed in parallel from registers plus the few bits a
    // done cycle changes (slot g, the merged slots, the seeded slot; a take
    // that leads to a decision consumes up to `arrived`).  The serial sets in
    // the block below are kept for a simulation check.
    logic         done_now, seed_now, g_fin, g_elig_pre, g_elig_take;
    assign done_now    = (state == S_GROW) && grow_done;
    assign seed_now    = seed_valid && !seed_full;
    // slot g after this done: the budget rule of the slot update below
    assign g_fin       = grow_cluster_valid &&
                         (budget_set[g] ? (budget[g] <= OG_W'(1)) : (over_grow_step == '0));
    assign g_elig_pre  = !g_fin && !grow_pause_req;
    assign g_elig_take = !g_fin && (!grow_pause_req || (grow_pause_round < arrived));

    logic [C-1:0] g_hot, seed_hot, wake, keep, e_pre, e_take;
    always_comb
        for (int c = 0; c < C; c++) begin
            g_hot[c]    = (c == int'(g));
            seed_hot[c] = (c == int'(next_slot));
            wake[c]     = paused[c] && (unpause_round[c] < arrived);
        end
    assign keep   = done_now ? ~(g_hot | grow_merged) : '1;
    assign e_pre  = (active & ~finished & ~paused & keep)
                  | ((done_now && g_elig_pre)  ? g_hot : '0) | (seed_now ? seed_hot : '0);
    assign e_take = (active & ~finished & (~paused | wake) & keep)
                  | ((done_now && g_elig_take) ? g_hot : '0) | (seed_now ? seed_hot : '0);

    function automatic logic [SLOT_W-1:0] lowest(input logic [C-1:0] v);
        lowest = '0;
        for (int c = C - 1; c >= 0; c--) if (v[c]) lowest = SLOT_W'(c);
    endfunction

    logic              any_pre, any_pre_above, any_take, any_take_above;
    logic [SLOT_W-1:0] pick_pre, pick_take;
    assign any_pre        = |e_pre;
    assign any_pre_above  = |(e_pre & above_mask);
    assign any_take       = |e_take;
    assign any_take_above = |(e_take & above_mask);
    assign pick_pre  = (g_valid && any_pre_above) ? lowest(e_pre & above_mask) : lowest(e_pre);
    assign pick_take = (TAKE_MODE == 3 && g_valid && any_take_above)
                     ? lowest(e_take & above_mask) : lowest(e_take);

    logic         take, to_arrived, decide_after, reject_now, stuck_now, go_seed;
    logic [C-1:0] elig_pre, above_pre, elig_post, above_post, pick_vec;
    logic [SLOT_W-1:0] pick;
    logic         drop;
    logic         err_push_full;

    always_comb begin
        // defaults: hold
        state_n = state;
        needs_seed_n = needs_seed; arrived_n = arrived; consumed_n = consumed;
        shot_open_n = shot_open; last_seen_n = last_seen; discarding_n = discarding;
        active_n = active; paused_n = paused; stored_valid_n = stored_valid;
        finished_n = finished; budget_set_n = budget_set;
        unpause_round_n = unpause_round; budget_n = budget;
        syndrome_n = syndrome; next_slot_n = next_slot; g_n = g; g_valid_n = g_valid;
        n_logical_n = n_logical_r;
        start_n = 1'b0; shot_reset_n = 1'b0;
        result_n = 1'b0; accept_n = 1'b0; reject_n = 1'b0; stuck_n = 1'b0;
        res_consumed_n = '0; res_arrived_n = '0; res_n_logical_n = '0;
        words_we = 1'b0; words_waddr = '0;
        take = 1'b0; to_arrived = 1'b0; decide_after = 1'b0; reject_now = 1'b0; stuck_now = 1'b0; go_seed = 1'b0;
        err_push_full = 1'b0;

        // --- the slot update at done ---
        if (state == S_GROW && grow_done) begin
            stored_valid_n[g] = grow_cluster_valid;
            if (!grow_cluster_valid)      budget_set_n[g] = 1'b0;
            else if (!budget_set[g]) begin budget_set_n[g] = 1'b1; budget_n[g] = over_grow_step; end
            else if (budget[g] != '0)     budget_n[g] = budget[g] - 1'b1;
            finished_n[g] = grow_cluster_valid & budget_set_n[g] & (budget_n[g] == '0);
            if (grow_pause_req) begin paused_n[g] = 1'b1; unpause_round_n[g] = grow_pause_round; end
            active_n = active_n & ~grow_merged;     // partners merged away
            paused_n = paused_n & ~grow_merged;     // the paused bus names live slots only
            n_logical_n = grow_n_logical;
        end
        elig_pre  = active_n & ~paused_n & ~finished_n;
        above_pre = elig_pre & above_mask;

        // --- the decision ---
        unique case (state)
        S_IDLE, S_WAIT: begin
            if (rounds_pending) begin
                take = 1'b1;
                if (needs_any) begin
                    state_n = S_SEED;          // the first seed issues now (SEED_REG: next cycle)
                    // a single-seed round with nothing more to seed: finish it now
                    if (seed_valid && last_of_round && !more_any) begin
                        to_arrived = 1'b1; decide_after = 1'b1;
                    end
                end else begin
                    to_arrived = 1'b1; decide_after = 1'b1;
                end
            end
        end

        S_SEED: begin
            if (round_done) begin
                take = 1'b1;                   // the next round to seed, or the rest
                if (!needs_any) begin to_arrived = 1'b1; decide_after = 1'b1; end
            end
        end

        S_GROW: begin
            if (grow_done) begin
                if (gap_reject || grow_stuck) begin
                    reject_now = 1'b1;
                end else begin
                    go_seed = rounds_pending &&
                              ((TAKE_MODE == 3) ||
                               (TAKE_MODE == 2 && !any_pre_above) ||
                               (TAKE_MODE == 1 && !any_pre));
                    if (go_seed) begin
                        take = 1'b1;
                        if (needs_any) state_n = S_SEED;   // seeds from the next cycle on
                        else begin to_arrived = 1'b1; decide_after = 1'b1; end
                    end else begin
                        decide_after = 1'b1;
                    end
                end
            end
        end

        S_RESET: begin
            if (!shot_reset_r && !grow_busy) state_n = S_IDLE;
        end

        default: state_n = S_IDLE;
        endcase

        // --- consume ---
        if (take) begin
            consumed_n = to_arrived ? arrived : seed_round + 1'b1;
            if (needs_any) syndrome_n = syndrome | words[seed_round];
            if (TAKE_MODE != 3) g_valid_n = 1'b0;   // a new loop / pass starts at the lowest slot
            for (int c = 0; c < C; c++)
                if (unpause_round_n[c] < consumed_n) paused_n[c] = 1'b0;
        end

        // --- seed ---
        if (seed_valid) begin
            if (seed_full) begin
                reject_now = 1'b1; stuck_now = 1'b1;   // result this cycle, Grow's stuck path
            end else begin
                active_n[next_slot[SLOT_W-1:0]]       = 1'b1;
                paused_n[next_slot[SLOT_W-1:0]]       = 1'b0;
                stored_valid_n[next_slot[SLOT_W-1:0]] = 1'b0;
                finished_n[next_slot[SLOT_W-1:0]]     = 1'b0;
                budget_set_n[next_slot[SLOT_W-1:0]]   = 1'b0;
                next_slot_n = next_slot + 1'b1;
            end
        end

        // --- after the consume: start the next eligible slot, accept, or wait ---
        elig_post  = active_n & ~paused_n & ~finished_n;
        above_post = elig_post & above_mask;
        pick_vec   = (g_valid_n && above_post != '0) ? above_post : elig_post;
        pick = '0;
        for (int c = C - 1; c >= 0; c--) if (pick_vec[c]) pick = SLOT_W'(c);

        if (reject_now) begin
            result_n = 1'b1; reject_n = 1'b1; stuck_n = grow_stuck | stuck_now;
        end else if (decide_after) begin
            if (take ? any_take : any_pre) begin
                g_n = take ? pick_take : pick_pre; g_valid_n = 1'b1; start_n = 1'b1; state_n = S_GROW;
            end else if (last_seen && consumed_n == arrived) begin
                result_n = 1'b1; accept_n = 1'b1;
            end else begin
                state_n = S_WAIT;
            end
        end

        // --- result: everything of the shot clears at this edge ---
        if (result_n) begin
            res_consumed_n = consumed_n; res_arrived_n = arrived; res_n_logical_n = n_logical_n;
            shot_reset_n = 1'b1; state_n = S_RESET; start_n = 1'b0;
            active_n = '0; paused_n = '0; stored_valid_n = '0; finished_n = '0; budget_set_n = '0;
            unpause_round_n = '0; budget_n = '0;
            needs_seed_n = '0; syndrome_n = '0; next_slot_n = '0; g_n = '0; g_valid_n = 1'b0;
            n_logical_n = '0; consumed_n = '0; arrived_n = '0; last_seen_n = 1'b0;
            discarding_n = shot_open;   // the rest of a shot still arriving is ignored
        end

        // --- push (after the result: a round landing in the result's edge of a still-open shot is dropped) ---
        drop = discarding_n;
        if (round_valid) begin
            if (!drop) begin
                if (arrived_n >= RCNT_W'(TOTAL_ROUNDS)) begin
                    err_push_full = 1'b1;
                end else begin
                    words_we = 1'b1; words_waddr = arrived_n;
                    needs_seed_n[arrived_n] = round_fired;
                    arrived_n = arrived_n + 1'b1;
                end
            end
            if (round_first) shot_open_n = 1'b1;
            if (round_last) begin
                shot_open_n = 1'b0; discarding_n = 1'b0;
                if (!drop) last_seen_n = 1'b1;
            end
        end
    end

    // sequential
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_RESET;
            needs_seed <= '0; arrived <= '0; consumed <= '0;
            shot_open <= 1'b0; last_seen <= 1'b0; discarding <= 1'b0;
            active <= '0; paused <= '0; stored_valid <= '0; finished <= '0; budget_set <= '0;
            unpause_round <= '0; budget <= '0;
            syndrome <= '0; next_slot <= '0; g <= '0; g_valid <= 1'b0;
            start_r <= 1'b0; shot_reset_r <= 1'b0; n_logical_r <= '0;
            result_valid_r <= 1'b0; accept_r <= 1'b0; reject_r <= 1'b0; stuck_r <= 1'b0;
            consumed_r <= '0; arrived_r <= '0; result_n_logical_r <= '0;
        end else begin
            state <= state_n;
            needs_seed <= needs_seed_n; arrived <= arrived_n; consumed <= consumed_n;
            shot_open <= shot_open_n; last_seen <= last_seen_n; discarding <= discarding_n;
            active <= active_n; paused <= paused_n; stored_valid <= stored_valid_n;
            finished <= finished_n; budget_set <= budget_set_n;
            unpause_round <= unpause_round_n; budget <= budget_n;
            syndrome <= syndrome_n; next_slot <= next_slot_n; g <= g_n; g_valid <= g_valid_n;
            start_r <= start_n; shot_reset_r <= shot_reset_n; n_logical_r <= n_logical_n;
            result_valid_r <= result_n;
            if (result_n) begin
                accept_r <= accept_n; reject_r <= reject_n; stuck_r <= stuck_n;
                consumed_r <= res_consumed_n; arrived_r <= res_arrived_n;
                result_n_logical_r <= res_n_logical_n;
            end
        end
    end

    // Round words: written by the push only, never cleared.  Address and enable
    // come from registers and the round inputs, not from this cycle's result
    // (a first round goes to entry 0, any other to `arrived`); a round of a
    // shot ending at this edge lands in an entry nothing reads any more.
    logic [RCNT_W-1:0] words_slot;
    assign words_slot = round_first ? '0 : arrived;
    always_ff @(posedge clk) begin
        if (round_valid && !discarding && words_slot < RCNT_W'(TOTAL_ROUNDS))
            words[words_slot] <= round_bits;
    end
    // synthesis translate_off
    // the parallel decision against the serial sets it replaces
    always_ff @(posedge clk or posedge rst)
        if (!rst) begin
            if (done_now && ((elig_pre != '0) != any_pre || (above_pre != '0) != any_pre_above))
                $error("PGE: parallel eligible set before the take differs from the serial one");
            if (decide_after && !reject_now) begin
                if ((elig_post != '0) != (take ? any_take : any_pre))
                    $error("PGE: parallel 'any eligible' differs from the serial one");
                else if (elig_post != '0 && pick != (take ? pick_take : pick_pre))
                    $error("PGE: parallel pick %0d differs from the serial pick %0d",
                           take ? pick_take : pick_pre, pick);
            end
        end
    // synthesis translate_on

    // synthesis translate_off
    always_ff @(posedge clk or posedge rst)
        if (!rst && words_we && !(round_valid && !discarding && words_slot == words_waddr))
            $error("PGE: a pushed round is not written where the push logic expects it");
    // synthesis translate_on

    // the seeds of the round taken in this cycle (no reset: read only in SEED)
    generate
        if (SEED_REG) begin : g_seed_reg
            always_ff @(posedge clk) begin
                if (take && needs_any)   seed_pending <= words[seed_round] & ~grow_owned_checks;
                else if (seed_valid)     seed_pending <= seed_rest;
            end
        end else begin : g_no_seed_reg
            assign seed_pending = '0;
        end
    endgenerate

    // outputs
    assign result_valid   = result_valid_r;
    assign accept         = result_valid_r & accept_r;
    assign reject         = result_valid_r & reject_r;
    assign stuck          = result_valid_r & stuck_r;
    assign consumed_round = result_valid_r ? consumed_r : '0;
    assign arrived_round  = result_valid_r ? arrived_r : '0;
    assign n_logical      = result_valid_r ? result_n_logical_r : '0;

    // protocol checks (simulation only)
    // synthesis translate_off
    always_ff @(posedge clk or posedge rst) begin
        if (!rst) begin
            if (round_valid && round_first && shot_open)
                $error("PGE: round_first while a shot is open");
            if (round_valid && !round_first && !shot_open)
                $error("PGE: round with no shot open");
            if (round_valid && (round_fired !== (|round_bits)))
                $error("PGE: round_fired disagrees with round_bits");
            if (err_push_full)
                $error("PGE: round buffer full");
        end
    end
    // synthesis translate_on

endmodule
