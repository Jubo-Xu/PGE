// tb_Grow.sv - replay a grow vector set through Grow and compare against the
// golden model (mirror of emulator/tests/pge/test_grow.cpp).
//
// Vectors from hardware/verification/pge/gen_grow_vectors.py: every op the
// sequencer issues (shot_reset, seed, step) on sampled shots of a committed
// table set, with Grow's expected answers; the DUT loads the set's own .mem
// files.  Compared per winner (found, fault, vw, absorb, in order), per step
// (cluster_valid, n_logical, merged_clusters, pause_req / pause_round, stuck = 0,
// no beat when none was recorded, done timing, and when the set carries state
// the tables after the step), per seed (owned_checks, row, owner, dp) and per
// shot (busy during the walk, image restored).  Per-beat c_idx is not compared.
// State is read by hierarchical reference (nothing visible to synthesis).
//
// MEM_DIR = the table set's flat/ view, VECTOR_DIR = the vector set's
// grow_<name>.mem files; defaults = surface_d5r5 tables + surface_r6 vectors,
// relative to hardware/rtl (XSim adds the files by bare name: set both to "").
// The geometry must match the two manifests (load_vectors fails loudly).  Other
// sets as -G overrides:
//   surface_r6_bps1  (same tables) M=1 N_OPS=2050 N_SEEDS=315 N_STEPS=1635 N_WINNERS=1635
//                    VECTOR_DIR=.../grow_vectors/surface_r6_bps1/
//   bb_r7            BANKS=16 DEPTH=16 DMAX=35 ENTRIES=541 N_FAULT=2232 FID_W=12 CHECKS_PER_FAULT=6
//                    INDEX_W=8 POS_W=6 SLOT_W=8 N_OBS=12 ROUND_W=3 N_OPS=247 N_SEEDS=75 N_STEPS=162
//                    N_WINNERS=648 MEM_DIR=.../pge_b16_m4_q16__bb_n72d6r6p0.001/flat/ VECTOR_DIR=.../grow_vectors/bb_r7/
//   surface_d3_og40  BANKS=8 DEPTH=3 DMAX=48 ENTRIES=94 N_FAULT=219 FID_W=8 CHECKS_PER_FAULT=4 INDEX_W=5
//                    POS_W=6 SLOT_W=5 N_OBS=1 ROUND_W=2 N_OPS=797 N_SEEDS=34 N_STEPS=703 N_WINNERS=2812
//                    MEM_DIR=.../pge_b16_m4_q16__surface_d3r3p0.001/flat/ VECTOR_DIR=.../grow_vectors/surface_d3_og40/
//   cultivation_d3d9 BANKS=16 DEPTH=40 DMAX=257 ENTRIES=2652 N_FAULT=11689 FID_W=14 CHECKS_PER_FAULT=10
//                    INDEX_W=10 POS_W=9 SLOT_W=10 N_OBS=1 ROUND_W=4 N_OPS=768 N_SEEDS=205 N_STEPS=553
//                    N_WINNERS=2212 MEM_DIR=.../pge_b16_m4_q16__cultivation_d3d9p0.001/flat/ VECTOR_DIR=.../grow_vectors/cultivation_d3d9/
// +trace=<step> prints one line per cycle of that step.
`timescale 1ns / 1ps

module tb_Grow #(
    // the table set (manifest.json of pge_b16_m4_q16__surface_d5r5p0.001)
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
    // the vector set (manifest.json of grow_vectors/surface_r6)
    parameter int M         = 4,
    parameter int SLOT_W    = 7,
    parameter int N_OBS     = 1,
    parameter int ROUND_W   = 3,
    parameter int NL_W      = 16,
    parameter int N_OPS     = 1291,
    parameter int N_SEEDS   = 315,
    parameter int N_STEPS   = 876,
    parameter int N_WINNERS = 3504,
    parameter bit STATE     = 1'b1,
    parameter     MEM_DIR    = "../verification/pge/tables/pge_b16_m4_q16__surface_d5r5p0.001/flat/",
    parameter     VECTOR_DIR = "../verification/pge/grow_vectors/surface_r6/"
);

    localparam int WIDTH = BANKS * DEPTH;
    localparam int C     = 1 << SLOT_W;
    localparam int CNT_W = $clog2(M + 1);

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // ---- DUT ports ----
    logic                            shot_reset, seed_valid, start, prev_cluster_valid;
    logic [INDEX_W-1:0]              seed_check;
    logic [SLOT_W-1:0]               seed_slot, start_slot;
    logic [ROUND_W-1:0]              current_round;
    logic [WIDTH-1:0]                syndrome;
    logic [C-1:0]                    paused;
    logic [C-1:0][ROUND_W-1:0]       unpause_round;
    logic                            busy, done, cluster_valid, pause_req, stuck;
    logic [WIDTH-1:0]                owned_checks;
    logic [31:0]                     n_logical;
    logic [C-1:0]                    merged_clusters;
    logic [ROUND_W-1:0]              pause_round;

    Grow #(.WIDTH(WIDTH), .BANKS(BANKS), .DMAX(DMAX), .ENTRIES(ENTRIES), .N_FAULT(N_FAULT),
           .FID_W(FID_W), .W_W(W_W), .VW_W(VW_W), .M(M), .SLOT_W(SLOT_W),
           .CHECKS_PER_FAULT(CHECKS_PER_FAULT), .INDEX_W(INDEX_W), .POS_W(POS_W),
           .N_OBS(N_OBS), .ROUND_W(ROUND_W), .TREE_STAGES(0),
           .RREF_BANKS(BANKS), .RREF_DEPTH(DEPTH), .MEM_DIR(MEM_DIR)) dut (
        .clk(clk), .rst(rst), .shot_reset(shot_reset),
        .seed_valid(seed_valid), .seed_check(seed_check), .seed_slot(seed_slot),
        .start(start), .start_slot(start_slot), .current_round(current_round),
        .syndrome(syndrome), .prev_cluster_valid(prev_cluster_valid),
        .paused(paused), .unpause_round(unpause_round),
        .busy(busy), .owned_checks(owned_checks),
        .done(done), .cluster_valid(cluster_valid), .n_logical(n_logical),
        .merged_clusters(merged_clusters), .pause_req(pause_req),
        .pause_round(pause_round), .stuck(stuck));

    // ========================================================================
    //  vectors
    // ========================================================================
    logic [1:0]              ops            [N_OPS];
    logic [INDEX_W-1:0]      seed_check_v   [N_SEEDS];
    logic [SLOT_W-1:0]       seed_slot_v    [N_SEEDS];
    logic [SLOT_W-1:0]       step_slot      [N_STEPS];
    logic [ROUND_W-1:0]      step_round     [N_STEPS];
    logic [WIDTH-1:0]        step_syndrome  [N_STEPS];
    logic                    step_prev_valid[N_STEPS];
    logic [C-1:0]            step_paused    [N_STEPS];
    logic [C*ROUND_W-1:0]    step_unpause   [N_STEPS];
    logic [CNT_W-1:0]        step_n_winners [N_STEPS];
    logic                    winner_found_v [N_WINNERS];
    logic [FID_W-1:0]        winner_fault_v [N_WINNERS];
    logic [VW_W-1:0]         winner_vw_v    [N_WINNERS];
    logic                    winner_absorb_v[N_WINNERS];
    logic                    exp_sent       [N_STEPS];
    logic                    exp_cluster_valid [N_STEPS];
    logic [NL_W-1:0]         exp_n_logical  [N_STEPS];
    logic [C-1:0]            exp_merged     [N_STEPS];
    logic                    exp_pause_req  [N_STEPS];
    logic [ROUND_W-1:0]      exp_pause_round[N_STEPS];
    logic [WIDTH-1:0]        st_has_available [N_STEPS];
    logic [WIDTH-1:0]        st_owned       [N_STEPS];
    logic [WIDTH*SLOT_W-1:0] st_owner       [N_STEPS];
    logic [WIDTH-1:0]        st_cluster_row [N_STEPS];
    logic [WIDTH*VW_W-1:0]   st_dp          [N_STEPS];

    task automatic load_vectors();
        int n_seed_ops, n_step_ops, sum_w;
        $display("tb_Grow: tables from '%s', vectors from '%s'", MEM_DIR, VECTOR_DIR);
        $readmemb({VECTOR_DIR, "grow_ops.mem"},                ops);
        $readmemb({VECTOR_DIR, "grow_seed_check.mem"},         seed_check_v);
        $readmemb({VECTOR_DIR, "grow_seed_slot.mem"},          seed_slot_v);
        $readmemb({VECTOR_DIR, "grow_step_slot.mem"},          step_slot);
        $readmemb({VECTOR_DIR, "grow_step_round.mem"},         step_round);
        $readmemb({VECTOR_DIR, "grow_step_syndrome.mem"},      step_syndrome);
        $readmemb({VECTOR_DIR, "grow_step_prev_valid.mem"},    step_prev_valid);
        $readmemb({VECTOR_DIR, "grow_step_paused.mem"},        step_paused);
        $readmemb({VECTOR_DIR, "grow_step_unpause_round.mem"}, step_unpause);
        $readmemb({VECTOR_DIR, "grow_step_n_winners.mem"},     step_n_winners);
        $readmemb({VECTOR_DIR, "grow_winner_found.mem"},       winner_found_v);
        $readmemb({VECTOR_DIR, "grow_winner_fault.mem"},       winner_fault_v);
        $readmemb({VECTOR_DIR, "grow_winner_vw.mem"},          winner_vw_v);
        $readmemb({VECTOR_DIR, "grow_winner_absorb.mem"},      winner_absorb_v);
        $readmemb({VECTOR_DIR, "grow_exp_sent.mem"},           exp_sent);
        $readmemb({VECTOR_DIR, "grow_exp_cluster_valid.mem"},  exp_cluster_valid);
        $readmemb({VECTOR_DIR, "grow_exp_n_logical.mem"},      exp_n_logical);
        $readmemb({VECTOR_DIR, "grow_exp_merged.mem"},         exp_merged);
        $readmemb({VECTOR_DIR, "grow_exp_pause_req.mem"},      exp_pause_req);
        $readmemb({VECTOR_DIR, "grow_exp_pause_round.mem"},    exp_pause_round);
        if (STATE) begin
            $readmemb({VECTOR_DIR, "grow_st_has_available.mem"}, st_has_available);
            $readmemb({VECTOR_DIR, "grow_st_owned.mem"},         st_owned);
            $readmemb({VECTOR_DIR, "grow_st_owner.mem"},         st_owner);
            $readmemb({VECTOR_DIR, "grow_st_cluster_row.mem"},   st_cluster_row);
            $readmemb({VECTOR_DIR, "grow_st_dp.mem"},            st_dp);
        end

        // $readmemb under-fills silently: a wrong N_* would look like a hardware fault
        n_seed_ops = 0; n_step_ops = 0; sum_w = 0;
        for (int i = 0; i < N_OPS; i++) begin
            if (ops[i] == 2'd1) n_seed_ops++;
            if (ops[i] == 2'd2) n_step_ops++;
        end
        for (int s = 0; s < N_STEPS; s++) sum_w += int'(step_n_winners[s]);
        if (n_seed_ops != N_SEEDS || n_step_ops != N_STEPS)
            $fatal(1, "ops hold %0d seeds and %0d steps, N_SEEDS %0d N_STEPS %0d",
                   n_seed_ops, n_step_ops, N_SEEDS, N_STEPS);
        if (sum_w != N_WINNERS)
            $fatal(1, "winner counts sum to %0d, N_WINNERS is %0d", sum_w, N_WINNERS);
        if ($isunknown(ops[N_OPS-1]) || $isunknown(seed_check_v[N_SEEDS-1]) ||
            $isunknown(step_slot[N_STEPS-1]) || $isunknown(winner_found_v[N_WINNERS-1]))
            $fatal(1, "a vector file is shorter than its N_* parameter");
    endtask

    // ========================================================================
    //  the table image, for the walk check (same files the DUT loads)
    // ========================================================================
    logic [DMAX-1:0]  avail_img [BANKS][DEPTH];
    logic [WIDTH-1:0] has_img   [1];
    logic [DMAX-1:0]  t_avail   [DEPTH];

    // "00".."99" for a bank number, with no $sformatf involved (XSim-safe)
    function automatic string bank2(input int v);
        bank2 = {string'(byte'(8'd48 + 8'(v / 10))), string'(byte'(8'd48 + 8'(v % 10)))};
    endfunction

    task automatic load_image();
        for (int b = 0; b < BANKS; b++) begin
            $readmemb({MEM_DIR, "available_bank", bank2(b), ".mem"}, t_avail);
            for (int o = 0; o < DEPTH; o++) avail_img[b][o] = t_avail[o];
        end
        $readmemb({MEM_DIR, "has_available.mem"}, has_img);
    endtask

    // ========================================================================
    //  the DUT's tables by hierarchical reference, packed per check
    //  (check k = offset * BANKS + bank; the st_* files use the same stride)
    // ========================================================================
    logic [WIDTH*DMAX-1:0]   tbl_avail;
    logic [WIDTH*VW_W-1:0]   tbl_dp;
    logic [WIDTH*SLOT_W-1:0] tbl_owner;
    genvar gb, go;
    generate
        for (gb = 0; gb < BANKS; gb++) begin : g_peek_bank
            for (go = 0; go < DEPTH; go++) begin : g_peek_off
                localparam int K = go * BANKS + gb;
                assign tbl_avail[K*DMAX +: DMAX]     = dut.u_tables.g_bank[gb].u_bank.u_available.mem[go];
                assign tbl_dp[K*VW_W +: VW_W]        = dut.u_tables.g_bank[gb].u_bank.u_dp.mem[go];
                assign tbl_owner[K*SLOT_W +: SLOT_W] = dut.u_tables.g_bank[gb].u_bank.u_owner.mem[go];
            end
        end
    endgenerate

    // the owner slot of check k as the tables answer it: merged_into[check_owner]
    function automatic logic [SLOT_W-1:0] owner_of(input int k);
        return dut.u_tables.merged_into[tbl_owner[k*SLOT_W +: SLOT_W]];
    endfunction

    // the row of a slot: every owned check whose slot number is that slot
    function automatic logic [WIDTH-1:0] row_of(input int c);
        row_of = '0;
        for (int k = 0; k < WIDTH; k++)
            if (dut.u_tables.owned_checks_r[k] && dut.u_tables.check_slot[k] == SLOT_W'(c))
                row_of[k] = 1'b1;
    endfunction

    function automatic logic [WIDTH*DMAX-1:0] avail_image();
        logic [WIDTH*DMAX-1:0] v;
        for (int k = 0; k < WIDTH; k++) v[k*DMAX +: DMAX] = avail_img[k % BANKS][k / BANKS];
        return v;
    endfunction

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
        shot_reset = 1'b0; seed_valid = 1'b0; start = 1'b0;
    endtask

    task automatic wait_not_busy(input int limit, input string what);
        int n;
        n = 0;
        forever begin
            #1;
            if (busy === 1'b0) break;
            if (++n > limit) begin chk(1'b0, {what, ": still busy after the limit"}); break; end
            step();
        end
    endtask

    // ---- ops ----
    task automatic op_shot_reset(input int shot);
        string w;
        w = $sformatf("shot %0d reset", shot);
        shot_reset = 1'b1; #1;
        chk(busy === 1'b1, {w, ": busy in the shot_reset cycle"});
        step(); shot_reset = 1'b0;
        wait_not_busy(DEPTH + 4, w);
        chk(dut.u_tables.has_available_r === has_img[0], {w, ": has_available image restored"});
        chk(dut.u_tables.owned_checks_r === '0,          {w, ": owned_checks cleared"});
        chk(tbl_avail === avail_image(),                 {w, ": available image restored"});
    endtask

    task automatic op_seed(input int i);
        string w;
        logic [WIDTH-1:0] row;
        int check, slot;
        w = $sformatf("seed %0d", i);
        check = int'(seed_check_v[i]); slot = int'(seed_slot_v[i]);
        #1;
        chk(busy === 1'b0, {w, ": not busy"});
        seed_valid = 1'b1; seed_check = seed_check_v[i]; seed_slot = seed_slot_v[i];
        step(); seed_valid = 1'b0; #1;
        row = '0; row[check] = 1'b1;
        chk(owned_checks[check] === 1'b1,              {w, ": owned_checks bit"});
        chk(row_of(slot) === row,           {w, ": row"});
        chk(owner_of(check) === seed_slot_v[i],        {w, ": owner"});
        chk(tbl_dp[check*VW_W +: VW_W] === '0,         {w, ": dp 0"});
    endtask

    int n_steps_run = 0, n_no_beat = 0, n_bypass = 0, n_winners_seen = 0;
    int gap_hist [0:15];
    int trace_step;

    task automatic op_step(input int s, inout int wi);
        string w;
        int g, n_w, cycle_n, got_w, step_done_cycle, done_cycle, k, gap;
        logic sent, owners_ok;
        w = $sformatf("step %0d", s);
        g = int'(step_slot[s]); n_w = int'(step_n_winners[s]); sent = exp_sent[s];
        #1;
        chk(busy === 1'b0, {w, ": not busy before start"});

        paused = step_paused[s];
        for (int c = 0; c < C; c++) unpause_round[c] = step_unpause[s][c*ROUND_W +: ROUND_W];
        start = 1'b1; start_slot = step_slot[s]; current_round = step_round[s];
        syndrome = step_syndrome[s]; prev_cluster_valid = step_prev_valid[s];

        cycle_n = 0; got_w = 0; step_done_cycle = -1; done_cycle = -1;
        forever begin
            if (cycle_n > 0) start = 1'b0;
            #1;
            if (trace_step == s)
                $display("  c%0d state %0d winner_valid %b found %b absorb %b step_done %b | fifo count %0d waiting %b valid %b last %b | engine out_valid %b update_finish %b | done %b",
                         cycle_n, dut.state, dut.scan_winner_valid, dut.scan_winner_found, dut.check_absorb,
                         dut.scan_step_done, dut.u_fifo.count, dut.u_fifo.waiting, dut.fifo_valid, dut.fifo_last,
                         dut.engine_out_valid, dut.engine_update_finish, done);
            // busy follows the state register: low in the start cycle itself, high after
            if (cycle_n > 0) chk(busy === 1'b1, {w, ": busy during the step"});
            // a no-beat step sends the engine nothing, not even an empty last beat
            if (!sent && dut.fifo_valid) chk(1'b0, {w, ": beat to the engine in a no-beat step"});
            if (dut.scan_winner_valid) begin
                k = wi + got_w;
                if (got_w < n_w) begin
                    chk(dut.scan_winner_found === winner_found_v[k], $sformatf("%s winner %0d: found", w, got_w));
                    if (winner_found_v[k]) begin
                        chk(dut.scan_winner_fault === winner_fault_v[k],
                            $sformatf("%s winner %0d: fault %0d vs %0d", w, got_w, dut.scan_winner_fault, winner_fault_v[k]));
                        chk(dut.scan_winner_vw === winner_vw_v[k],
                            $sformatf("%s winner %0d: vw %0d vs %0d", w, got_w, dut.scan_winner_vw, winner_vw_v[k]));
                        chk(dut.check_absorb === winner_absorb_v[k], $sformatf("%s winner %0d: absorb", w, got_w));
                    end
                end else begin
                    chk(1'b0, {w, ": more winners than recorded"});
                end
                got_w++;
                if (dut.scan_step_done) step_done_cycle = cycle_n;
            end
            if (done) begin
                done_cycle = cycle_n;
                chk(got_w == n_w, $sformatf("%s: winner count %0d vs %0d", w, got_w, n_w));
                chk(cluster_valid === exp_cluster_valid[s],        {w, ": cluster_valid"});
                chk(n_logical === 32'(exp_n_logical[s]),           {w, ": n_logical"});
                chk(merged_clusters === exp_merged[s],             {w, ": merged_clusters"});
                chk(pause_req === exp_pause_req[s],                {w, ": pause_req"});
                chk(pause_round === (exp_pause_req[s] ? exp_pause_round[s] : '0), {w, ": pause_round"});
                chk(stuck === 1'b0,                                {w, ": not stuck"});
                chk(step_done_cycle >= 0,                          {w, ": step_done seen before done"});
                if (step_done_cycle >= 0) begin
                    gap = done_cycle - step_done_cycle;
                    gap_hist[(gap > 15) ? 15 : gap]++;
                    if (!sent) begin
                        chk(gap == 1, $sformatf("%s: no-beat done at step_done + 1 (gap %0d)", w, gap));
                        n_no_beat++;
                    end else begin
                        // verdict 2 cycles after the last accepted beat (= the step_done cycle with the bypass)
                        chk(gap >= 2, $sformatf("%s: done >= step_done + 2 (gap %0d)", w, gap));
                        if (gap == 2) n_bypass++;
                    end
                end
                if (STATE) begin
                    chk(dut.u_tables.has_available_r === st_has_available[s], {w, ": has_available"});
                    chk(dut.u_tables.owned_checks_r === st_owned[s],          {w, ": owned_checks"});
                    chk(row_of(int'(g)) === st_cluster_row[s],           {w, ": cluster_row"});
                    owners_ok = 1'b1;
                    for (int k2 = 0; k2 < WIDTH; k2++)
                        if (st_owned[s][k2] && owner_of(k2) !== st_owner[s][k2*SLOT_W +: SLOT_W]) owners_ok = 1'b0;
                    chk(owners_ok,                 {w, ": owners"});
                    chk(tbl_dp === st_dp[s],       {w, ": dp"});
                end
            end else begin
                chk(cluster_valid === 1'b0 && n_logical === 32'd0 && merged_clusters === '0 &&
                    pause_req === 1'b0 && pause_round === '0 && stuck === 1'b0,
                    {w, ": results 0 without done"});
            end
            step();
            cycle_n++;
            if (done_cycle >= 0) break;
            if (cycle_n > 20000) begin chk(1'b0, {w, ": no done after 20000 cycles"}); break; end
        end
        start = 1'b0; #1;
        chk(busy === 1'b0, {w, ": not busy the cycle after done"});
        wi += n_w;
        n_steps_run++; n_winners_seen += n_w;
    endtask

    // ========================================================================
    //  main
    // ========================================================================
    int shot, seed, stp, wi;

    initial begin
        if (!$value$plusargs("trace=%d", trace_step)) trace_step = -1;
        for (int i = 0; i < 16; i++) gap_hist[i] = 0;
        load_vectors();
        load_image();
        $display("tb_Grow: %0d ops, m %0d, C %0d%s", N_OPS, M, C, STATE ? ", with state" : "");

        drive_idle();
        seed_check = '0; seed_slot = '0; start_slot = '0; current_round = '0; syndrome = '0;
        prev_cluster_valid = 1'b0; paused = '0; unpause_round = '0;
        rst = 1'b1; repeat (2) @(posedge clk); #1; rst = 1'b0;
        wait_not_busy(DEPTH + 4, "after rst");

        shot = 0; seed = 0; stp = 0; wi = 0;
        for (int i = 0; i < N_OPS; i++) begin
            case (ops[i])
                2'd0: begin op_shot_reset(shot); shot++; end
                2'd1: begin op_seed(seed); seed++; end
                default: begin op_step(stp, wi); stp++; end
            endcase
            drive_idle(); step();      // one idle cycle between ops
        end
        chk(wi == N_WINNERS, "every recorded winner consumed");

        $display("shots %0d, seeds %0d, steps %0d (no-beat %0d, bypass-timed %0d), winners %0d",
                 shot, seed, n_steps_run, n_no_beat, n_bypass, n_winners_seen);
        $write("done - step_done gap histogram:");
        for (int i = 0; i < 16; i++) if (gap_hist[i] != 0) $write(" %0d:%0d", i, gap_hist[i]);
        $write("\n");

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_Grow: PASS (%0d checks)", n_checks);
        else $display("tb_Grow: FAIL (%0d of %0d checks failed)", errors, n_checks);
        $finish;
    end

endmodule
