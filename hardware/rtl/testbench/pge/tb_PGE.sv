// tb_PGE.sv - replay a grow vector set through the PGE top (mirror of
// emulator/tests/pge/test_pge.cpp).
//
// The testbench plays the upstream: rounds fed one at a time as run_sync does
// (the next only once the top is quiet); the top must issue exactly the
// recorded op stream (every seed and start, in order) and Grow must answer
// every step as recorded.  The first step with a non-zero recorded n_logical
// must end the shot with a reject one cycle after its done; the remaining ops
// are skipped and the remaining rounds, fed back to back, must be ignored.  A
// shot whose ops all run ends with an accept once its last round is fed.  Op
// timing is asserted only when no round was pushed in between.  +trace=<shot>
// prints that shot.
//
// MEM_DIR = the table set's flat/ view (loaded by the DUT), VECTOR_DIR = the
// grow_*.mem files, both string prefixes; the geometry must match the two
// manifests (load_vectors $fatals on a mismatch).  Sets as -G overrides:
//   surface_r6        the defaults
//   surface_r6_bps1   M=1 N_OPS=2050 N_SEEDS=315 N_STEPS=1635 VECTOR_DIR=.../grow_vectors/surface_r6_bps1/
//   bb_r7             BANKS=16 DEPTH=16 DMAX=35 ENTRIES=541 N_FAULT=2232 FID_W=12 CHECKS_PER_FAULT=6 INDEX_W=8
//                     POS_W=6 SLOT_W=8 N_OBS=12 ROUND_W=3 TOTAL_ROUNDS=7 N_SHOTS=10 N_OPS=247 N_SEEDS=75 N_STEPS=162
//                     MEM_DIR=.../pge_b16_m4_q16__bb_n72d6r6p0.001/flat/ VECTOR_DIR=.../grow_vectors/bb_r7/
//   surface_d3_og40   BANKS=8 DEPTH=3 DMAX=48 ENTRIES=94 N_FAULT=219 FID_W=8 CHECKS_PER_FAULT=4 INDEX_W=5 POS_W=6
//                     SLOT_W=5 N_OBS=1 ROUND_W=2 TOTAL_ROUNDS=4 N_SHOTS=60 OVER_GROW=40 N_OPS=797 N_SEEDS=34 N_STEPS=703
//                     MEM_DIR=.../pge_b16_m4_q16__surface_d3r3p0.001/flat/ VECTOR_DIR=.../grow_vectors/surface_d3_og40/
//   cultivation_d3d9  BANKS=16 DEPTH=40 DMAX=257 ENTRIES=2652 N_FAULT=11689 FID_W=14 CHECKS_PER_FAULT=10 INDEX_W=10
//                     POS_W=9 SLOT_W=10 N_OBS=1 ROUND_W=4 TOTAL_ROUNDS=11 N_SHOTS=10 N_OPS=768 N_SEEDS=205 N_STEPS=553
//                     MEM_DIR=.../pge_b16_m4_q16__cultivation_d3d9p0.001/flat/ VECTOR_DIR=.../grow_vectors/cultivation_d3d9/
`timescale 1ns / 1ps
module tb_PGE #(
    parameter int BANKS            = 8,
    parameter int DEPTH            = 15,
    parameter int DMAX             = 80,
    parameter int ENTRIES          = 705,
    parameter int N_FAULT          = 1677,
    parameter int FID_W            = 11,
    parameter int W_W              = 16,
    parameter int VW_W             = 16,
    parameter int CHECKS_PER_FAULT = 4,
    parameter int INDEX_W          = 7,
    parameter int POS_W            = 7,
    parameter int M            = 4,
    parameter int SLOT_W       = 7,
    parameter int N_OBS        = 1,
    parameter int ROUND_W      = 3,
    parameter int NL_W         = 16,
    parameter int TOTAL_ROUNDS = 6,
    parameter int N_SHOTS      = 100,
    parameter int OVER_GROW    = 5,
    parameter int OG_W         = 8,
    parameter int N_OPS        = 1291,
    parameter int N_SEEDS      = 315,
    parameter int N_STEPS      = 876,
    parameter     MEM_DIR    = "../verification/pge/tables/pge_b16_m4_q16__surface_d5r5p0.001/flat/",
    parameter     VECTOR_DIR = "../verification/pge/grow_vectors/surface_r6/"
);

    localparam int WIDTH  = BANKS * DEPTH;
    localparam int C      = 1 << SLOT_W;
    localparam int RCNT_W = $clog2(TOTAL_ROUNDS + 1);
    // the DUT's state encoding (PGE.sv: IDLE, SEED, WAIT, GROW, RESET)
    localparam int ST_IDLE = 0, ST_SEED = 1, ST_WAIT = 2, ST_GROW = 3, ST_RESET = 4;

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // ---- DUT ports ----
    logic              round_valid, round_first, round_last, round_fired;
    logic [WIDTH-1:0]  round_bits;
    logic [OG_W-1:0]   over_grow_step;
    logic              result_valid, accept, reject, stuck;
    logic [RCNT_W-1:0] consumed_round, arrived_round;
    logic [31:0]       n_logical;

    PGE #(.WIDTH(WIDTH), .BANKS(BANKS), .DMAX(DMAX), .ENTRIES(ENTRIES), .N_FAULT(N_FAULT),
          .FID_W(FID_W), .W_W(W_W), .VW_W(VW_W), .M(M), .SLOT_W(SLOT_W),
          .CHECKS_PER_FAULT(CHECKS_PER_FAULT), .INDEX_W(INDEX_W), .POS_W(POS_W),
          .N_OBS(N_OBS), .ROUND_W(ROUND_W), .TREE_STAGES(0),
          .RREF_BANKS(BANKS), .RREF_DEPTH(DEPTH),
          .TOTAL_ROUNDS(TOTAL_ROUNDS), .OG_W(OG_W), .TAKE_MODE(1), .MEM_DIR(MEM_DIR)) dut (
        .clk(clk), .rst(rst),
        .round_valid(round_valid), .round_first(round_first), .round_last(round_last),
        .round_fired(round_fired), .round_bits(round_bits), .over_grow_step(over_grow_step),
        .result_valid(result_valid), .accept(accept), .reject(reject), .stuck(stuck),
        .consumed_round(consumed_round), .arrived_round(arrived_round), .n_logical(n_logical));

    // ========================================================================
    //  vectors
    // ========================================================================
    logic [1:0]           ops             [N_OPS];
    logic [INDEX_W-1:0]   seed_check_v    [N_SEEDS];
    logic [SLOT_W-1:0]    seed_slot_v     [N_SEEDS];
    logic [SLOT_W-1:0]    step_slot       [N_STEPS];
    logic [ROUND_W-1:0]   step_round      [N_STEPS];
    logic [WIDTH-1:0]     step_syndrome   [N_STEPS];
    logic                 step_prev_valid [N_STEPS];
    logic [C-1:0]         step_paused     [N_STEPS];
    logic [C*ROUND_W-1:0] step_unpause    [N_STEPS];
    logic                 exp_cluster_valid [N_STEPS];
    logic [NL_W-1:0]      exp_n_logical   [N_STEPS];
    logic [C-1:0]         exp_merged      [N_STEPS];
    logic                 exp_pause_req   [N_STEPS];
    logic [WIDTH-1:0]     round_word      [N_SHOTS*TOTAL_ROUNDS];

    // the ops of every shot: ops[op_begin[s] .. op_end[s]) follow shot s's marker
    int op_begin [N_SHOTS];
    int op_end   [N_SHOTS];
    int seed_of_op [N_OPS];
    int step_of_op [N_OPS];

    task automatic load_vectors();
        int n_shot_ops, n_seed_ops, n_step_ops, s;
        $display("tb_PGE: tables from '%s', vectors from '%s'", MEM_DIR, VECTOR_DIR);
        $readmemb({VECTOR_DIR, "grow_ops.mem"},                ops);
        $readmemb({VECTOR_DIR, "grow_seed_check.mem"},         seed_check_v);
        $readmemb({VECTOR_DIR, "grow_seed_slot.mem"},          seed_slot_v);
        $readmemb({VECTOR_DIR, "grow_step_slot.mem"},          step_slot);
        $readmemb({VECTOR_DIR, "grow_step_round.mem"},         step_round);
        $readmemb({VECTOR_DIR, "grow_step_syndrome.mem"},      step_syndrome);
        $readmemb({VECTOR_DIR, "grow_step_prev_valid.mem"},    step_prev_valid);
        $readmemb({VECTOR_DIR, "grow_step_paused.mem"},        step_paused);
        $readmemb({VECTOR_DIR, "grow_step_unpause_round.mem"}, step_unpause);
        $readmemb({VECTOR_DIR, "grow_exp_cluster_valid.mem"},  exp_cluster_valid);
        $readmemb({VECTOR_DIR, "grow_exp_n_logical.mem"},      exp_n_logical);
        $readmemb({VECTOR_DIR, "grow_exp_merged.mem"},         exp_merged);
        $readmemb({VECTOR_DIR, "grow_exp_pause_req.mem"},      exp_pause_req);
        $readmemb({VECTOR_DIR, "grow_round_word.mem"},         round_word);

        // $readmemb under-fills silently: a wrong N_* would look like a hardware fault
        n_shot_ops = 0; n_seed_ops = 0; n_step_ops = 0; s = -1;
        for (int i = 0; i < N_OPS; i++) begin
            seed_of_op[i] = n_seed_ops; step_of_op[i] = n_step_ops;
            case (ops[i])
                2'd0: begin
                    if (s >= 0) op_end[s] = i;
                    s++; n_shot_ops++;
                    if (s < N_SHOTS) op_begin[s] = i + 1;
                end
                2'd1: n_seed_ops++;
                default: n_step_ops++;
            endcase
        end
        if (s >= 0 && s < N_SHOTS) op_end[s] = N_OPS;
        if (n_shot_ops != N_SHOTS || n_seed_ops != N_SEEDS || n_step_ops != N_STEPS)
            $fatal(1, "ops hold %0d shots, %0d seeds and %0d steps; N_SHOTS %0d N_SEEDS %0d N_STEPS %0d",
                   n_shot_ops, n_seed_ops, n_step_ops, N_SHOTS, N_SEEDS, N_STEPS);
        if ($isunknown(ops[N_OPS-1]) || $isunknown(seed_check_v[N_SEEDS-1]) ||
            $isunknown(step_slot[N_STEPS-1]) || $isunknown(round_word[N_SHOTS*TOTAL_ROUNDS-1]))
            $fatal(1, "a vector file is shorter than its N_* parameter");
    endtask

    // ========================================================================
    //  checking
    // ========================================================================
    int errors = 0, n_checks = 0;

    task automatic chk(input logic ok, input string what);
        n_checks++;
        if (ok !== 1'b1) begin
            errors++;
            if (errors <= 60) $display("  FAIL: %s", what);
        end
    endtask

    // ---- time ----
    task automatic step();          // to one unit after the next posedge
        @(posedge clk); #1;
    endtask
    task automatic drive_idle();
        round_valid = 1'b0; round_first = 1'b0; round_last = 1'b0;
    endtask

    // ---- the shot being played ----
    int   shot, op_i, op_end_i, step_in_flight, last_step, rounds_fed, reject_due;
    logic shot_closed, result_seen;
    int   cycle, last_seed_cycle, last_done_cycle, last_push_cycle, prev_event;   // 1 seed, 2 start, 3 done
    int   gap_ss [0:15], gap_sx [0:15], gap_ds [0:15], gap_dx [0:15];             // seed->seed, seed->start, done->seed, done->start
    int   n_accepted = 0, n_rejected = 0, n_skipped = 0, n_seeds = 0, n_steps = 0;
    int   trace_shot;

    function automatic int clip(input int v);
        return (v < 0) ? 0 : (v > 15) ? 15 : v;
    endfunction

    task automatic begin_shot(input int s);
        shot = s;
        if (s >= 0 && s < N_SHOTS) begin op_i = op_begin[s]; op_end_i = op_end[s]; end
        else begin op_i = 0; op_end_i = 0; end
        step_in_flight = -1; last_step = -1; shot_closed = 1'b0; reject_due = -1;
        rounds_fed = 0; result_seen = 1'b0; prev_event = 0;
        last_seed_cycle = -1; last_done_cycle = -1;
    endtask

    // what the top does this cycle, checked against the recording
    task automatic observe();
        string w, ws;
        logic  sv, st, dn, pb, ub, rej_ok, acc_ok;
        int    k, s;
        logic [RCNT_W-1:0] r1;
        w = $sformatf("shot %0d c%0d", shot, cycle);
        sv = dut.grow_seed_valid; st = dut.start_r; dn = dut.grow_done;
        if (trace_shot == shot)
            $display("  %s state %0d consumed %0d arrived %0d seed %b start %b done %b busy %b result %b",
                     w, dut.state, dut.consumed, dut.arrived, sv, st, dn, dut.grow_busy, result_valid);

        chk(!(sv && st), {w, ": seed and start in one cycle"});
        if (sv) begin
            if (!shot_closed && op_i < op_end_i && ops[op_i] == 2'd1) begin
                k = seed_of_op[op_i];
                chk(dut.grow_seed_check === seed_check_v[k],
                    $sformatf("%s seed %0d: check %0d vs %0d", w, k, dut.grow_seed_check, seed_check_v[k]));
                chk(dut.grow_seed_slot === seed_slot_v[k], $sformatf("%s seed %0d: slot", w, k));
                op_i++; n_seeds++;
            end else begin
                chk(1'b0, $sformatf("%s: unexpected seed check %0d slot %0d", w, dut.grow_seed_check, dut.grow_seed_slot));
            end
            if (prev_event == 1) begin
                gap_ss[clip(cycle - last_seed_cycle)]++;
                if (last_push_cycle < last_seed_cycle) chk(cycle - last_seed_cycle <= 2, {w, ": seed gap"});
            end else if (prev_event == 3) begin
                gap_ds[clip(cycle - last_done_cycle)]++;
                if (last_push_cycle < last_done_cycle) chk(cycle - last_done_cycle <= 2, {w, ": done to seed gap"});
            end
            last_seed_cycle = cycle; prev_event = 1;
        end
        if (st) begin
            if (!shot_closed && op_i < op_end_i && ops[op_i] == 2'd2) begin
                s = step_of_op[op_i];
                ws = $sformatf("%s step %0d", w, s);
                chk(dut.g === step_slot[s], $sformatf("%s: slot %0d vs %0d", ws, dut.g, step_slot[s]));
                chk(dut.grow_current_round === step_round[s],     {ws, ": round"});
                chk(dut.syndrome === step_syndrome[s],            {ws, ": syndrome"});
                chk(dut.grow_prev_valid === step_prev_valid[s],   {ws, ": prev_cluster_valid"});
                pb = (dut.paused === step_paused[s]);
                ub = 1'b1;
                for (int c = 0; c < C; c++)
                    if (step_paused[s][c] && dut.unpause_round[c] !== step_unpause[s][c*ROUND_W +: ROUND_W]) ub = 1'b0;
                chk(pb, {ws, ": paused bus"});
                chk(ub, {ws, ": unpause_round bus"});
                step_in_flight = s; op_i++; n_steps++;
            end else begin
                chk(1'b0, $sformatf("%s: unexpected start slot %0d", w, dut.g));
            end
            if (prev_event == 1) begin
                gap_sx[clip(cycle - last_seed_cycle)]++;
                if (last_push_cycle < last_seed_cycle) chk(cycle - last_seed_cycle <= 2, {w, ": seed to start gap"});
            end else if (prev_event == 3) begin
                gap_dx[clip(cycle - last_done_cycle)]++;
                if (last_push_cycle < last_done_cycle) chk(cycle - last_done_cycle == 1, {w, ": start one cycle after done"});
            end
            prev_event = 2;
        end
        if (dn) begin
            chk(step_in_flight >= 0, {w, ": done without a start"});
            if (step_in_flight >= 0) begin
                s = step_in_flight;
                ws = $sformatf("%s step %0d", w, s);
                chk(dut.grow_cluster_valid === exp_cluster_valid[s],   {ws, ": cluster_valid"});
                chk(dut.grow_n_logical === 32'(exp_n_logical[s]),      {ws, ": n_logical"});
                chk(dut.grow_merged === exp_merged[s],                 {ws, ": merged_clusters"});
                chk(dut.grow_pause_req === exp_pause_req[s],           {ws, ": pause_req"});
                chk(dut.grow_stuck === 1'b0,                           {ws, ": not stuck"});
                last_step = s; step_in_flight = -1;
                if (exp_n_logical[s] != '0) begin
                    // the model keeps going; the top must stop here
                    shot_closed = 1'b1; reject_due = cycle + 1;
                    n_skipped += op_end_i - op_i;
                end
            end
            last_done_cycle = cycle; prev_event = 3;
        end
        if (result_valid) begin
            chk(!result_seen, {w, ": second result"});
            rej_ok = shot_closed && (reject_due == cycle);
            acc_ok = !shot_closed && (rounds_fed == TOTAL_ROUNDS) && (op_i == op_end_i);
            chk(rej_ok || acc_ok, {w, ": unexpected result"});
            if (rej_ok) begin
                chk(reject === 1'b1 && accept === 1'b0, {w, ": reject"});
                r1 = RCNT_W'(step_round[last_step]) + 1'b1;
                chk(consumed_round === r1 && arrived_round === r1,
                    $sformatf("%s: reject at round %0d (consumed %0d, arrived %0d)", w, r1, consumed_round, arrived_round));
                chk(n_logical === 32'(exp_n_logical[last_step]), {w, ": reject n_logical"});
                n_rejected++;
            end else if (acc_ok) begin
                chk(accept === 1'b1 && reject === 1'b0, {w, ": accept"});
                chk(consumed_round === RCNT_W'(TOTAL_ROUNDS) && arrived_round === RCNT_W'(TOTAL_ROUNDS),
                    {w, ": accept consumed / arrived"});
                chk(n_logical === ((last_step >= 0) ? 32'(exp_n_logical[last_step]) : 32'd0), {w, ": accept n_logical"});
                n_accepted++;
            end
            chk(stuck === 1'b0, {w, ": not stuck"});
            result_seen = 1'b1;
        end else begin
            chk(accept === 1'b0 && reject === 1'b0 && stuck === 1'b0 && consumed_round === '0 &&
                arrived_round === '0 && n_logical === 32'd0, {w, ": results 0 without result_valid"});
            if (reject_due == cycle) chk(1'b0, {w, ": reject result missing one cycle after done"});
        end
    endtask

    // one cycle: inputs already driven; settle, observe, then the edge
    task automatic run_cycle();
        #1; observe(); step(); cycle++; drive_idle();
    endtask

    task automatic push_round(input int r);
        logic [WIDTH-1:0] word;
        word = round_word[shot * TOTAL_ROUNDS + r];
        round_valid = 1'b1; round_first = (r == 0); round_last = (r == TOTAL_ROUNDS - 1);
        round_fired = |word; round_bits = word;
        last_push_cycle = cycle;
        run_cycle();
        rounds_fed++;
    endtask

    function automatic logic quiet();
        return ((int'(dut.state) == ST_IDLE) || (int'(dut.state) == ST_WAIT)) && (dut.consumed == dut.arrived);
    endfunction

    // run until the top is quiet or the shot has its result
    task automatic run_until_quiet();
        for (int n = 0; n < 200000; n++) begin
            #1;
            if (result_seen || quiet()) return;
            run_cycle();
        end
        chk(1'b0, $sformatf("shot %0d: not quiet after 200000 cycles", shot));
    endtask
    task automatic run_until_result();
        for (int n = 0; n < 200000; n++) begin
            #1;
            if (result_seen) return;
            run_cycle();
        end
        chk(1'b0, $sformatf("shot %0d: no result after 200000 cycles", shot));
    endtask

    task automatic play_shot(input int s);
        begin_shot(s);
        for (int r = 0; r < TOTAL_ROUNDS; r++) begin
            push_round(r);
            if (!result_seen) run_until_quiet();
            // after an early reject the remaining rounds go in back to back
        end
        run_until_result();
        if (!shot_closed)
            chk(op_i == op_end_i, $sformatf("shot %0d: every recorded op issued (%0d of %0d)", s, op_i - op_begin[s], op_end_i - op_begin[s]));
        chk(step_in_flight < 0, $sformatf("shot %0d: no step left in flight", s));
    endtask

    // ========================================================================
    //  main
    // ========================================================================
    initial begin
        if (!$value$plusargs("trace=%d", trace_shot)) trace_shot = -1;
        for (int i = 0; i < 16; i++) begin gap_ss[i] = 0; gap_sx[i] = 0; gap_ds[i] = 0; gap_dx[i] = 0; end
        load_vectors();
        $display("tb_PGE: %0d shots, %0d rounds, m %0d, C %0d, over_grow %0d", N_SHOTS, TOTAL_ROUNDS, M, C, OVER_GROW);

        drive_idle();
        round_fired = 1'b0; round_bits = '0; over_grow_step = OG_W'(OVER_GROW);
        cycle = 0; last_push_cycle = -1;
        begin_shot(-1); shot_closed = 1'b1;          // nothing may happen before the first shot
        rst = 1'b1; repeat (2) @(posedge clk); #1; rst = 1'b0;
        // the walk after rst; the state machine waits for it
        for (int n = 0; n < DEPTH + 8 && int'(dut.state) != ST_IDLE; n++) run_cycle();
        chk(int'(dut.state) == ST_IDLE, "IDLE after the reset walk");

        for (int s = 0; s < N_SHOTS; s++) play_shot(s);
        // a few cycles after the last shot: nothing may happen
        begin_shot(N_SHOTS); shot_closed = 1'b1;
        for (int n = 0; n < DEPTH + 8; n++) run_cycle();

        $display("shots %0d: accepted %0d, rejected %0d (%0d recorded ops skipped after the reject), seeds %0d, steps %0d, cycles %0d",
                 N_SHOTS, n_accepted, n_rejected, n_skipped, n_seeds, n_steps, cycle);
        $write("seed->seed gaps:");  for (int i = 0; i < 16; i++) if (gap_ss[i]) $write(" %0d:%0d", i, gap_ss[i]); $write("\n");
        $write("seed->start gaps:"); for (int i = 0; i < 16; i++) if (gap_sx[i]) $write(" %0d:%0d", i, gap_sx[i]); $write("\n");
        $write("done->seed gaps:");  for (int i = 0; i < 16; i++) if (gap_ds[i]) $write(" %0d:%0d", i, gap_ds[i]); $write("\n");
        $write("done->start gaps:"); for (int i = 0; i < 16; i++) if (gap_dx[i]) $write(" %0d:%0d", i, gap_dx[i]); $write("\n");

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_PGE: PASS (%0d checks)", n_checks);
        else $display("tb_PGE: FAIL (%0d of %0d checks failed)", errors, n_checks);
        $finish;
    end

endmodule
