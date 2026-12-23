// tb_PGE_batch.sv - run a shot stream through the PGE top at a chosen arrival
// schedule and record the latency of every shot (mirror of
// emulator/tools/pge_batch.cpp: same CSV / JSON, same cycle numbering).
//
// The stream (verification/pge/gen_shot_stream.py) holds TOTAL_ROUNDS round
// words per shot in pi space and, with HAS_EXPECTED, the model's verdicts.
// Shots are independent: round 0 goes in the first IDLE cycle after the
// previous shot, the rest on the schedule until the result; a result before
// the last round aborts the shot (tail never pushed, rst pulsed one cycle).
// See pge_batch.cpp for the columns and why the expected verdicts agree
// exactly only on a slow schedule.
// Parameters: the set's geometry (scripts/pge_params.py prints the -G list),
// MEM_DIR, STREAM_DIR, N_SHOTS / STREAM_SHOTS, OVER_GROW, HAS_EXPECTED.  Plusargs:
//   +out=<dir>          existing directory for shots.csv and summary.json (required)
//   +period=N           every gap N cycles          (one of the two)
//   +gaps=g1,g2,...     TOTAL_ROUNDS-1 gaps in cycles
//   +strict             FAIL on any round / verdict mismatch
//   +quiet              no per-1000-shot progress line
//   +start=N            hold rst N extra cycles before the first shot (netlist sims)
// With `define PGE_SYNTH_TOP the DUT is `pge_top`, the parameter-free wrapper of a
// synthesis bundle (hardware/synth/gen_synth.py); the parameters must then equal
// the wrapper's.
`timescale 1ns / 1ps
module tb_PGE_batch #(
    parameter int BANKS            = 8,
    parameter int DEPTH            = 3,
    parameter int DMAX             = 48,
    parameter int ENTRIES          = 94,
    parameter int N_FAULT          = 219,
    parameter int FID_W            = 8,
    parameter int W_W              = 16,
    parameter int VW_W             = 16,
    parameter int CHECKS_PER_FAULT = 4,
    parameter int INDEX_W          = 5,
    parameter int POS_W            = 6,
    parameter int M            = 4,
    parameter int SLOT_W       = 5,
    parameter int N_OBS        = 1,
    parameter int ROUND_W      = 2,
    parameter int TOTAL_ROUNDS = 4,
    parameter int OG_W         = 8,
    parameter int N_SHOTS      = 60,       // shots to run (the first N_SHOTS of the stream)
    parameter int STREAM_SHOTS = 60,       // shots in the stream files (>= N_SHOTS)
    parameter int OVER_GROW    = 40,
    parameter int HAS_EXPECTED = 1,
    parameter     MEM_DIR    = "../verification/pge/tables/pge_b16_m4_q16__surface_d3r3p0.001/flat/",
    parameter     STREAM_DIR = "../verification/pge/streams/surface_d3_og40/",
    parameter int C          = 1 << SLOT_W,   // cluster slots (the set's max_clusters)
    parameter int STAGE2_STEPS = 0,           // RREF classify steps per cycle; 0 = M
    parameter bit FIFO_BYPASS  = 1'b1,        // RREF input FIFO same-cycle pass-through
    parameter bit LATE_VERDICT = 1'b0,        // RREF verdict one cycle after the pivots
    parameter bit SEED_REG     = 1'b0         // seeds from a register, from the cycle after the take
);

    localparam int WIDTH  = BANKS * DEPTH;
    localparam int RCNT_W = $clog2(TOTAL_ROUNDS + 1);
    localparam int ST_IDLE = 0;
    localparam int LIMIT = 1000000;   // cycles a shot or a reset may take before the tb gives up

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

`ifdef PGE_SYNTH_TOP
    // synthesis bundles (synth/gen_synth.py): the parameter-free wrapper with this set's
    // literal parameters; the testbench's parameters must equal the wrapper's
    pge_top dut (
`else
    PGE #(.WIDTH(WIDTH), .BANKS(BANKS), .DMAX(DMAX), .ENTRIES(ENTRIES), .N_FAULT(N_FAULT),
          .FID_W(FID_W), .W_W(W_W), .VW_W(VW_W), .M(M), .SLOT_W(SLOT_W),
          .CHECKS_PER_FAULT(CHECKS_PER_FAULT), .INDEX_W(INDEX_W), .POS_W(POS_W),
          .N_OBS(N_OBS), .ROUND_W(ROUND_W), .TREE_STAGES(0),
          .RREF_BANKS(BANKS), .RREF_DEPTH(DEPTH), .STAGE2_STEPS(STAGE2_STEPS),
          .FIFO_BYPASS(FIFO_BYPASS), .LATE_VERDICT(LATE_VERDICT), .SEED_REG(SEED_REG), .TOTAL_ROUNDS(TOTAL_ROUNDS), .OG_W(OG_W), .TAKE_MODE(1), .MEM_DIR(MEM_DIR), .C(C)) dut (
`endif
        .clk(clk), .rst(rst),
        .round_valid(round_valid), .round_first(round_first), .round_last(round_last),
        .round_fired(round_fired), .round_bits(round_bits), .over_grow_step(over_grow_step),
        .result_valid(result_valid), .accept(accept), .reject(reject), .stuck(stuck),
        .consumed_round(consumed_round), .arrived_round(arrived_round), .n_logical(n_logical));

    // ========================================================================
    //  stream
    // ========================================================================
    logic [WIDTH-1:0]   round_word [STREAM_SHOTS*TOTAL_ROUNDS];
    logic [0:0]         exp_reject [STREAM_SHOTS];
    logic [ROUND_W:0]   exp_round  [STREAM_SHOTS];

    task automatic load_stream();
        $display("tb_PGE_batch: tables from '%s', stream from '%s'", MEM_DIR, STREAM_DIR);
        if (N_SHOTS > STREAM_SHOTS) $fatal(1, "N_SHOTS %0d > STREAM_SHOTS %0d", N_SHOTS, STREAM_SHOTS);
        $readmemh({STREAM_DIR, "stream_round_word.mem"}, round_word);
        if ($isunknown(round_word[N_SHOTS*TOTAL_ROUNDS-1]))
            $fatal(1, "stream_round_word.mem is shorter than N_SHOTS * TOTAL_ROUNDS");
        if (HAS_EXPECTED) begin
            $readmemh({STREAM_DIR, "stream_expected_reject.mem"}, exp_reject);
            $readmemh({STREAM_DIR, "stream_expected_round.mem"},  exp_round);
            if ($isunknown(exp_reject[N_SHOTS-1]) || $isunknown(exp_round[N_SHOTS-1]))
                $fatal(1, "an expected file is shorter than N_SHOTS");
        end
    endtask

    // ========================================================================
    //  schedule
    // ========================================================================
    int gaps   [TOTAL_ROUNDS];   // gaps[r] = cycles between round r-1 and round r
    int offset [TOTAL_ROUNDS];   // push cycle of round r relative to round 0

    task automatic make_schedule();
        int    period, r, v;
        string gaps_str, tok;
        gaps[0] = 0;
        if ($value$plusargs("gaps=%s", gaps_str)) begin
            r = 1; tok = "";
            for (int i = 0; i <= gaps_str.len(); i++) begin
                if (i == gaps_str.len() || gaps_str[i] == ",") begin
                    if (r >= TOTAL_ROUNDS) $fatal(1, "+gaps has more than TOTAL_ROUNDS-1 entries");
                    gaps[r++] = tok.atoi(); tok = "";
                end else tok = {tok, gaps_str[i]};
            end
            if (r != TOTAL_ROUNDS) $fatal(1, "+gaps needs exactly TOTAL_ROUNDS-1 entries");
        end else if ($value$plusargs("period=%d", period)) begin
            for (r = 1; r < TOTAL_ROUNDS; r++) gaps[r] = period;
        end else $fatal(1, "give +period=N or +gaps=g1,g2,...");
        offset[0] = 0;
        for (r = 1; r < TOTAL_ROUNDS; r++) begin
            if (gaps[r] < 1) $fatal(1, "every gap must be >= 1 cycle");
            offset[r] = offset[r-1] + gaps[r];
        end
    endtask

    // ========================================================================
    //  per-shot record
    // ========================================================================
    typedef struct {
        int  accept, reject, stuck, consumed, arrived;
        int  n_logical;
        longint c_first, c_last, c_result;
        int  early, aborted;
        longint reset_cycles;
        int  exp_reject, exp_round, verdict_match, round_match;
    } shot_t;
    shot_t rows [N_SHOTS];

    longint cycle = 0;
    bit     in_shot = 0;
    bit     result_seen;
    shot_t  cur;

    // ---- time ----
    task automatic step();          // to one unit after the next posedge
        @(posedge clk); #1;
    endtask
    task automatic drive_idle();
        round_valid = 1'b0; round_first = 1'b0; round_last = 1'b0; rst = 1'b0;
    endtask

    // the result, sampled before the edge of this cycle
    task automatic observe();
        if (result_valid) begin
            if (!in_shot) $fatal(1, "result with no shot in flight at cycle %0d", cycle);
            if (result_seen) $fatal(1, "second result in one shot at cycle %0d", cycle);
            result_seen  = 1'b1;
            cur.accept   = accept; cur.reject = reject; cur.stuck = stuck;
            cur.consumed = int'(consumed_round); cur.arrived = int'(arrived_round);
            cur.n_logical = int'(n_logical); cur.c_result = cycle;
        end
    endtask

    // one cycle: inputs already driven; settle, observe, then the edge
    task automatic run_cycle();
        #1; observe(); step(); cycle++; drive_idle();
    endtask

    task automatic drive_round(input int shot, input int r);
        logic [WIDTH-1:0] word;
        word = round_word[shot * TOTAL_ROUNDS + r];
        round_valid = 1'b1; round_first = (r == 0); round_last = (r == TOTAL_ROUNDS - 1);
        round_fired = |word; round_bits = word;
    endtask

    // run until the top is IDLE again, at a known cycle: the walk after a result (or
    // rst's release) is DEPTH + 1 cycles, + 2 when rst was pulsed.  The normal build
    // checks that rule on the state register; the PGE_SYNTH_TOP build (synthesis
    // netlist, no readable state) relies on it.
    task automatic wait_idle(input string what, input longint target, output longint spent);
        longint start;
        start = cycle;
`ifdef PGE_SYNTH_TOP
        while (cycle < target) run_cycle();
        spent = cycle - start;
`else
        for (longint n = 0; n < LIMIT; n++) begin
            #1;
            if (int'(dut.state) == ST_IDLE) begin
                spent = cycle - start;
                if (cycle != target)
                    $fatal(1, "top IDLE at cycle %0d, the walk rule says %0d (%s): update wait_idle's rule", cycle, target, what);
                return;
            end
            run_cycle();
        end
        $fatal(1, "top never returned to IDLE: %s", what);
`endif
    endtask

    task automatic play_shot(input int shot);
        int     next;
        longint spent;
        cur = '{default: 0};
        cur.exp_reject = -1; cur.exp_round = -1; cur.verdict_match = -1; cur.round_match = -1;
        cur.c_first = cycle; cur.c_last = cycle + offset[TOTAL_ROUNDS-1];
        in_shot = 1'b1; result_seen = 1'b0; next = 0;
        while (!result_seen) begin
            if (next < TOTAL_ROUNDS && cycle == cur.c_first + offset[next]) begin
                drive_round(shot, next); next++;
            end else if (next >= TOTAL_ROUNDS && cycle - cur.c_last > LIMIT)
                $fatal(1, "shot %0d: no result after %0d cycles", shot, LIMIT);
            run_cycle();
        end
        in_shot = 1'b0;
        cur.early = (next < TOTAL_ROUNDS);
        if (cur.early) begin                 // abort: the protocol restarts, so reset the top
            cur.aborted = 1;
            rst = 1'b1; run_cycle();         // one cycle of rst (drive_idle drops it)
        end
        wait_idle("after a result", cur.c_result + DEPTH + 1 + (cur.aborted ? 2 : 0), spent);
        cur.reset_cycles = cycle - cur.c_result;    // the rst cycle (if any) + the walk
        if (HAS_EXPECTED) begin
            cur.exp_reject = int'(exp_reject[shot]); cur.exp_round = int'(exp_round[shot]);
            // stuck (no candidate, or no free cluster slot) is a reject the model predicts too
            cur.verdict_match = cur.exp_reject ? (cur.reject && !cur.accept) : (cur.accept && !cur.reject);
            cur.round_match   = cur.verdict_match && (!cur.exp_reject || cur.consumed == cur.exp_round);
        end
        rows[shot] = cur;
    endtask

    // ========================================================================
    //  statistics
    // ========================================================================
    function automatic string stats_json(input longint q[$]);
        longint sorted[$];
        longint lo, hi, p50, p90, p99;
        real    mean;
        int     n, i50, i90, i99;
        n = q.size();
        if (n == 0) return "{\"n\": 0}";
        // a longint queue sorts as unsigned: shift by 2^40 so negative after_last values sort in place
        sorted = q;
        foreach (sorted[i]) sorted[i] = sorted[i] + (64'd1 << 40);
        sorted.sort();
        foreach (sorted[i]) sorted[i] = sorted[i] - (64'd1 << 40);
        mean = 0.0;
        foreach (sorted[i]) mean += real'(sorted[i]);
        mean = mean / real'(n);
        // index = floor(p * (n - 1) + 0.5), as pge_batch.cpp (a real -> int cast rounds in SV)
        i50 = int'($floor(0.5 * real'(n - 1) + 0.5));
        i90 = int'($floor(0.9 * real'(n - 1) + 0.5));
        i99 = int'($floor(0.99 * real'(n - 1) + 0.5));
        lo = sorted[0]; hi = sorted[n-1]; p50 = sorted[i50]; p90 = sorted[i90]; p99 = sorted[i99];
        return $sformatf("{\"n\": %0d, \"mean\": %0.6f, \"min\": %0d, \"max\": %0d, \"p50\": %0d, \"p90\": %0d, \"p99\": %0d}",
                         n, mean, lo, hi, p50, p90, p99);
    endfunction

    // sel: 0 all, 1 accepted, 2 rejected
    function automatic string group_json(input int sel);
        longint lat[$], after[$], rst_q[$];
        string  s_lat, s_after, s_rst;
        for (int i = 0; i < N_SHOTS; i++) begin
            if (sel == 1 && !rows[i].accept) continue;
            if (sel == 2 && !rows[i].reject) continue;
            lat.push_back(rows[i].c_result - rows[i].c_first);
            after.push_back(rows[i].c_result - rows[i].c_last);
            rst_q.push_back(rows[i].reset_cycles);
        end
        s_lat = stats_json(lat); s_after = stats_json(after); s_rst = stats_json(rst_q);
        return {"{\"latency\": ", s_lat, ", \"after_last\": ", s_after, ", \"reset_cycles\": ", s_rst, "}"};
    endfunction

    // ========================================================================
    //  main
    // ========================================================================
    initial begin
        string  out_dir, gaps_json, g_all, g_acc, g_rej;
        int     fd, n_acc, n_rej, n_stuck, n_early, n_vmm, n_rmm;
        bit     strict, quiet, ok;
        longint spent;
        int     start_cycles;

        if (!$value$plusargs("out=%s", out_dir)) $fatal(1, "give +out=<dir>");
        strict = $test$plusargs("strict");
        quiet  = $test$plusargs("quiet");
        if (!$value$plusargs("start=%d", start_cycles)) start_cycles = 0;
        load_stream();
        make_schedule();
        $write("tb_PGE_batch: %0d shots, %0d rounds, W %0d, m %0d, over_grow %0d, gaps", N_SHOTS, TOTAL_ROUNDS, WIDTH, M, OVER_GROW);
        for (int r = 1; r < TOTAL_ROUNDS; r++) $write(" %0d", gaps[r]);
        $write("\n");

        drive_idle();
        round_fired = 1'b0; round_bits = '0; over_grow_step = OG_W'(OVER_GROW);
        cycle = 0;
        // +start=N holds rst N extra cycles: a synthesized netlist under glbl's GSR (100 ns)
        // must not see its reset released before GSR is
        rst = 1'b1; repeat (1 + start_cycles) @(posedge clk); #1; rst = 1'b0;
        wait_idle("after rst", DEPTH + 1, spent);

        for (int s = 0; s < N_SHOTS; s++) begin
            play_shot(s);
            if (!quiet && ((s + 1) % 1000 == 0)) $display("  %0d / %0d shots, cycle %0d", s + 1, N_SHOTS, cycle);
        end

        // ---- shots.csv ----
        fd = $fopen({out_dir, "/shots.csv"}, "w");
        if (fd == 0) $fatal(1, "cannot write %s/shots.csv", out_dir);
        $fwrite(fd, "shot,accept,reject,stuck,consumed_round,arrived_round,n_logical,c_first,c_last,c_result,latency,after_last,early,aborted,reset_cycles,expected_reject,expected_round,verdict_match,round_match\n");
        n_acc = 0; n_rej = 0; n_stuck = 0; n_early = 0; n_vmm = 0; n_rmm = 0;
        for (int i = 0; i < N_SHOTS; i++) begin
            $fwrite(fd, "%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d\n",
                    i, rows[i].accept, rows[i].reject, rows[i].stuck, rows[i].consumed, rows[i].arrived,
                    rows[i].n_logical, rows[i].c_first, rows[i].c_last, rows[i].c_result,
                    rows[i].c_result - rows[i].c_first, rows[i].c_result - rows[i].c_last,
                    rows[i].early, rows[i].aborted, rows[i].reset_cycles,
                    rows[i].exp_reject, rows[i].exp_round, rows[i].verdict_match, rows[i].round_match);
            n_acc += rows[i].accept; n_rej += rows[i].reject; n_stuck += rows[i].stuck; n_early += rows[i].early;
            if (rows[i].verdict_match == 0) n_vmm++;
            if (rows[i].round_match == 0) n_rmm++;
        end
        $fclose(fd);

        // ---- summary.json ----
        gaps_json = "[";
        for (int r = 1; r < TOTAL_ROUNDS; r++) gaps_json = {gaps_json, (r > 1) ? ", " : "", $sformatf("%0d", gaps[r])};
        gaps_json = {gaps_json, "]"};
        fd = $fopen({out_dir, "/summary.json"}, "w");
        if (fd == 0) $fatal(1, "cannot write %s/summary.json", out_dir);
        $fwrite(fd, "{\n \"tables\": \"%s\",\n \"stream\": \"%s\",\n \"n_shots\": %0d,\n \"total_rounds\": %0d,\n \"m\": %0d,\n \"over_grow\": %0d,\n \"clusters\": %0d,\n \"gaps\": %s,\n",
                MEM_DIR, STREAM_DIR, N_SHOTS, TOTAL_ROUNDS, M, OVER_GROW, C, gaps_json);
        $fwrite(fd, " \"accepted\": %0d,\n \"rejected\": %0d,\n \"stuck\": %0d,\n \"early\": %0d,\n \"expected_available\": %s,\n",
                n_acc, n_rej, n_stuck, n_early, HAS_EXPECTED ? "true" : "false");
        if (HAS_EXPECTED) $fwrite(fd, " \"verdict_mismatches\": %0d,\n \"round_mismatches\": %0d,\n", n_vmm, n_rmm);
        else              $fwrite(fd, " \"verdict_mismatches\": null,\n \"round_mismatches\": null,\n");
        g_all = group_json(0); g_acc = group_json(1); g_rej = group_json(2);
        $fwrite(fd, " \"total_cycles\": %0d,\n \"all\": %s,\n \"accepted_shots\": %s,\n \"rejected_shots\": %s\n}\n",
                cycle, g_all, g_acc, g_rej);
        $fclose(fd);

        $write("shots %0d: accepted %0d, rejected %0d (%0d early), stuck %0d, cycles %0d", N_SHOTS, n_acc, n_rej, n_early, n_stuck, cycle);
        if (HAS_EXPECTED) $write(", verdict mismatches %0d, round mismatches %0d", n_vmm, n_rmm);
        $write("\n");
        ok = !(strict && HAS_EXPECTED && n_rmm > 0);
        repeat (4) @(posedge clk);
        if (ok) $display("tb_PGE_batch: PASS");
        else    $display("tb_PGE_batch: FAIL");
        $finish;
    end

endmodule
