// tb_Scan.sv - self-checking testbench for Scan on real compiler tables (mirror
// of emulator/tests/pge/test_scan.cpp).
//
// DUT and testbench load the SAME compiler .mem files by bare name: run with the
// set's flat/ view as CWD, or set MEM_DIR.  Reference = a SystemVerilog port of
// ref_scan.py on a snapshot of the external tables taken at step_start; the
// tables (available bits, dp) are testbench arrays modified during steps as the
// grow top would (winner bits cleared, dp garbage every fifth step), which
// exercises the exclusion list and the dp cache.  Winner k at cycle 3k and
// step_done at 3M for <= 1 check per bank.  Cases: zero-gap timing, empty
// boundary, 300 random steps (mid-step clears, dp garbage, absorption carried
// over), reset mid-step then a clean step.
//
// Defaults = bb_n72d6r6p0.001 (tables/pge_b16_m4_q16__bb_n72d6r6p0.001/flat).
// surface_d5r5: -GBANKS=8 -GDEPTH=15 -GDMAX=80 -GENTRIES=705 -GN_FAULT=1677
//   -GFID_W=11 -GSLOTS=4 -GINDEX_W=7 -GPOS_W=7 -GINFO_W=4
`timescale 1ns / 1ps

module tb_Scan #(
    parameter int BANKS   = 16,
    parameter int DEPTH   = 16,
    parameter int DMAX    = 35,
    parameter int ENTRIES = 541,
    parameter int N_FAULT = 2232,
    parameter int FID_W   = 12,
    parameter int W_W     = 16,
    parameter int VW_W    = 16,
    parameter int M       = 4,
    parameter int SLOTS   = 6,
    parameter int INDEX_W = 8,
    parameter int POS_W   = 6,
    parameter int INFO_W  = 15,
    parameter     MEM_DIR = ""
);

    localparam int WIDTH       = BANKS * DEPTH;
    localparam int OFF_W       = (DEPTH <= 1) ? 1 : $clog2(DEPTH);
    localparam int BANK_BITS   = (BANKS <= 1) ? 1 : $clog2(BANKS);
    localparam int ADDR_W      = (ENTRIES <= 1) ? 1 : $clog2(ENTRIES);
    localparam int CHECKS_W    = SLOTS * (1 + INDEX_W);
    localparam int POSITIONS_W = SLOTS * POS_W;
    localparam logic [W_W-1:0]  W_INF  = '1;
    localparam logic [VW_W-1:0] VW_INF = '1;
    localparam logic [VW_W-1:0] VW_MAX = VW_INF - 1'b1;

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // ---- DUT ports ----
    logic                        step_start, winner_valid, winner_found, step_done, busy;
    logic [WIDTH-1:0]            cluster_checks, has_available;
    logic [BANKS-1:0][OFF_W-1:0] rd_offset;
    logic [BANKS-1:0][DMAX-1:0]  available_word;
    logic [BANKS-1:0][VW_W-1:0]  dp_word;
    logic [FID_W-1:0]            winner_fault;
    logic [VW_W-1:0]             winner_vw;
    logic [CHECKS_W-1:0]         winner_checks;
    logic [POSITIONS_W-1:0]      winner_positions;
    logic [INFO_W-1:0]           winner_info;

    Scan #(.BANKS(BANKS), .DEPTH(DEPTH), .DMAX(DMAX), .ENTRIES(ENTRIES), .N_FAULT(N_FAULT),
           .FID_W(FID_W), .W_W(W_W), .VW_W(VW_W), .M(M), .SLOTS(SLOTS), .INDEX_W(INDEX_W),
           .POS_W(POS_W), .INFO_W(INFO_W), .TREE_STAGES(0), .MEM_DIR(MEM_DIR)) dut (
        .clk(clk), .rst(rst), .step_start(step_start),
        .cluster_checks(cluster_checks), .has_available(has_available),
        .rd_offset(rd_offset), .available_word(available_word), .dp_word(dp_word),
        .winner_valid(winner_valid), .winner_found(winner_found),
        .winner_fault(winner_fault), .winner_vw(winner_vw),
        .winner_checks(winner_checks), .winner_positions(winner_positions),
        .winner_info(winner_info), .step_done(step_done), .busy(busy));

    // ---- the external tables: asynchronous reads at rd_offset ----
    logic [DMAX-1:0] avail_tbl [BANKS][DEPTH];
    logic [VW_W-1:0] dp_tbl    [BANKS][DEPTH];
    always_comb begin
        for (int b = 0; b < BANKS; b++) begin
            available_word[b] = avail_tbl[b][rd_offset[b]];
            dp_word[b]        = dp_tbl[b][rd_offset[b]];
        end
    end

    // ---- the testbench's copy of the compiler tables ----
    logic [ADDR_W-1:0]      base   [BANKS][DEPTH];
    logic [FID_W-1:0]       fid    [BANKS][ENTRIES];
    logic [W_W-1:0]         wgt    [BANKS][ENTRIES];
    logic [DMAX-1:0]        avail_img [BANKS][DEPTH];
    logic [WIDTH-1:0]       has_img [1];
    logic [CHECKS_W-1:0]    f2c    [N_FAULT];
    logic [POSITIONS_W-1:0] posw   [N_FAULT];

    // per-bank loads through temporaries (readmemb into a 1-D array)
    logic [ADDR_W-1:0] t_base  [DEPTH];
    logic [FID_W-1:0]  t_fid   [ENTRIES];
    logic [W_W-1:0]    t_wgt   [ENTRIES];
    logic [DMAX-1:0]   t_avail [DEPTH];

    // "00".."99" for a bank number, with no $sformatf involved (XSim-safe)
    function automatic string bank2(input int v);
        bank2 = {string'(byte'(8'd48 + 8'(v / 10))), string'(byte'(8'd48 + 8'(v % 10)))};
    endfunction

    task automatic load_tables();
        for (int b = 0; b < BANKS; b++) begin
            for (int i = 0; i < ENTRIES; i++) begin t_fid[i] = '0; t_wgt[i] = '0; end
            $readmemb({MEM_DIR, "base_bank", bank2(b), ".mem"}, t_base);
            $readmemb({MEM_DIR, "fault_id_store_bank", bank2(b), ".mem"}, t_fid);
            $readmemb({MEM_DIR, "weight_store_bank", bank2(b), ".mem"}, t_wgt);
            $readmemb({MEM_DIR, "available_bank", bank2(b), ".mem"}, t_avail);
            for (int o = 0; o < DEPTH; o++) begin base[b][o] = t_base[o]; avail_img[b][o] = t_avail[o]; end
            for (int i = 0; i < ENTRIES; i++) begin fid[b][i] = t_fid[i]; wgt[b][i] = t_wgt[i]; end
        end
        $readmemb({MEM_DIR, "has_available.mem"}, has_img);
        $readmemb({MEM_DIR, "fault_to_checks.mem"}, f2c);
        $readmemb({MEM_DIR, "fault_positions.mem"}, posw);
    endtask

    int errors = 0;

    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    task automatic mismatch(input string tag, input string what, input int got, input int exp);
        errors++;
        if (errors < 20) $display("  MISMATCH %s: %s got %0d exp %0d", tag, what, got, exp);
    endtask

    // ---- arithmetic (quantization_hardware.py) ----
    function automatic logic [VW_W-1:0] widen(input logic [W_W-1:0] w);
        return (w == W_INF) ? VW_INF : VW_W'(w);
    endfunction
    function automatic logic [VW_W-1:0] sat_add(input logic [VW_W-1:0] a, input logic [VW_W-1:0] b);
        logic [VW_W:0] s;
        s = {1'b0, a} + {1'b0, b};
        if (a == VW_INF || b == VW_INF) return VW_INF;
        return (s > {1'b0, VW_MAX}) ? VW_MAX : s[VW_W-1:0];
    endfunction

    // ---- has_available maintained by the testbench ----
    logic [WIDTH-1:0] has_now;
    task automatic set_avail(input int pi, input logic [DMAX-1:0] w);
        avail_tbl[pi % BANKS][pi / BANKS] = w;
        has_now[pi] = (w != '0);
    endtask
    task automatic reset_tables();
        for (int pi = 0; pi < WIDTH; pi++) begin
            avail_tbl[pi % BANKS][pi / BANKS] = avail_img[pi % BANKS][pi / BANKS];
            dp_tbl[pi % BANKS][pi / BANKS]    = VW_INF;
        end
        has_now = has_img[0];
    endtask

    // ---- the reference: ref_scan.py in SystemVerilog ----
    logic [DMAX-1:0] snap_avail [BANKS][DEPTH];
    logic [VW_W-1:0] snap_dp    [BANKS][DEPTH];
    logic [DMAX-1:0] excl       [BANKS][DEPTH];
    logic [VW_W-1:0]  exp_vw [M];
    logic [FID_W-1:0] exp_f  [M];
    int               exp_n;

    task automatic ref_scan(input logic [WIDTH-1:0] cluster);
        logic [WIDTH-1:0] boundary;
        logic             found;
        logic [VW_W-1:0]  best_vw, vw;
        logic [FID_W-1:0] best_f, f;
        logic [DMAX-1:0]  elig;
        int               p, b, o, a;
        boundary = cluster & has_now;
        for (int bb = 0; bb < BANKS; bb++) for (int oo = 0; oo < DEPTH; oo++) begin
            snap_avail[bb][oo] = avail_tbl[bb][oo]; snap_dp[bb][oo] = dp_tbl[bb][oo]; excl[bb][oo] = '0;
        end
        exp_n = 0;
        for (int k = 0; k < M; k++) begin
            if (exp_n != k) continue;              // an earlier sweep found nothing
            found = 1'b0; best_vw = '0; best_f = '0;
            for (int pi = 0; pi < WIDTH; pi++) begin
                if (!boundary[pi]) continue;
                b = pi % BANKS; o = pi / BANKS;
                elig = snap_avail[b][o] & ~excl[b][o];
                if (elig == '0) continue;
                p = -1;
                for (int i = DMAX - 1; i >= 0; i--) if (elig[i]) p = i;
                a = base[b][o] + p;
                f = fid[b][a];
                vw = sat_add(snap_dp[b][o], widen(wgt[b][a]));
                if (!found || vw < best_vw || (vw == best_vw && f < best_f)) begin
                    found = 1'b1; best_vw = vw; best_f = f;
                end
            end
            if (found) begin
                exp_vw[exp_n] = best_vw; exp_f[exp_n] = best_f; exp_n++;
                // exclude the winner in every check it touches
                for (int i = 0; i < SLOTS; i++) begin
                    logic [INDEX_W-1:0] idx;
                    logic [POS_W-1:0]   pos;
                    if (!f2c[best_f][i * (1 + INDEX_W)]) continue;
                    idx = f2c[best_f][i * (1 + INDEX_W) + 1 +: INDEX_W];
                    pos = posw[best_f][i * POS_W +: POS_W];
                    excl[idx % BANKS][idx / BANKS][pos] = 1'b1;
                end
            end
        end
    endtask

    // ---- one step on the DUT, checked against exp_* ----
    int got_n, got_cycle [M], done_cycle, pulses;

    task automatic run_step(input logic [WIDTH-1:0] cluster, input logic mid_clear,
                            input logic dp_garbage, input int reset_at, input string tag);
        logic             fin;
        logic [FID_W-1:0] f;
        int               c;
        got_n = 0; done_cycle = -1; pulses = 0; fin = 1'b0;
        cluster_checks = cluster; has_available = has_now; step_start = 1'b1;
        for (c = 0; c < 400; c++) begin
            if (fin) continue;
            if (c > 0) step_start = 1'b0;
            rst = (c == reset_at);
            #1;
            if (c == 0 && !busy) mismatch(tag, "busy in the step_start cycle", busy, 1);
            if (winner_valid) begin
                pulses++;
                if (winner_found) begin
                    if (got_n < M) begin
                        if (got_n >= exp_n) mismatch(tag, "extra winner", winner_fault, -1);
                        else begin
                            if (winner_vw !== exp_vw[got_n]) mismatch(tag, $sformatf("winner %0d vw", got_n), winner_vw, exp_vw[got_n]);
                            if (winner_fault !== exp_f[got_n]) mismatch(tag, $sformatf("winner %0d fault", got_n), winner_fault, exp_f[got_n]);
                        end
                        got_cycle[got_n] = c;
                    end
                    got_n++;
                end
                if (step_done) done_cycle = c;
            end else begin
                if (step_done) mismatch(tag, "step_done without winner_valid", 1, 0);
                if (winner_found || winner_fault != '0) mismatch(tag, "winner outputs not zero", winner_fault, 0);
            end
            @(posedge clk); #1;
            if (reset_at >= 0 && c >= reset_at) begin
                rst = 1'b0; step_start = 1'b0; fin = 1'b1;
            end else begin
                // the grow top's writes land after the edge
                if (got_n > 0 && got_cycle[got_n - 1] == c) begin
                    f = exp_f[got_n - 1];
                    if (mid_clear)
                        for (int i = 0; i < SLOTS; i++) begin
                            logic [INDEX_W-1:0] idx;
                            logic [POS_W-1:0]   pos;
                            logic [DMAX-1:0]    w;
                            if (!f2c[f][i * (1 + INDEX_W)]) continue;
                            idx = f2c[f][i * (1 + INDEX_W) + 1 +: INDEX_W];
                            pos = posw[f][i * POS_W +: POS_W];
                            w = avail_tbl[idx % BANKS][idx / BANKS]; w[pos] = 1'b0;
                            set_avail(idx, w);
                        end
                    if (dp_garbage && got_n == 1)
                        for (int pi = 0; pi < WIDTH; pi++)
                            if (cluster[pi]) dp_tbl[pi % BANKS][pi / BANKS] = VW_W'(rnd() % VW_INF);
                end
                if (done_cycle >= 0) fin = 1'b1;
            end
        end
        step_start = 1'b0;
        if (reset_at < 0) begin
            if (got_n != exp_n) mismatch(tag, "winner count", got_n, exp_n);
            if (done_cycle < 0) mismatch(tag, "step_done", 0, 1);
            if (pulses != exp_n + ((exp_n < M) ? 1 : 0)) mismatch(tag, "pulse count", pulses, exp_n + ((exp_n < M) ? 1 : 0));
        end
    endtask

    function automatic logic [WIDTH-1:0] random_cluster(input int max_checks);
        logic [WIDTH-1:0] c;
        int n, pi;
        c = '0;
        n = 1 + rnd() % max_checks;
        for (int k = 0; k < n; k++) begin
            pi = rnd() % WIDTH;
            if (avail_img[pi % BANKS][pi / BANKS] != '0 || rnd() % 4 == 0) c[pi] = 1'b1;
        end
        return c;
    endfunction

    logic [WIDTH-1:0] cl;
    int n_full, n_short;

    initial begin
        rnd_state = 32'h2026_1019;
        load_tables();
        step_start = 0; cluster_checks = '0; has_available = '0; rst = 0;
        reset_tables();
        rst = 1; repeat (2) @(posedge clk); #1; rst = 0;

        // ---- 1. zero-gap timing ----
        // pick, per bank, the first non-empty offset; dp 0 there
        cl = '0;
        for (int b = 0; b < BANKS; b++) begin
            int picked;
            picked = 0;
            for (int o = 0; o < DEPTH; o++)
                if (!picked && avail_img[b][o] != '0) begin
                    cl[o * BANKS + b] = 1'b1; dp_tbl[b][o] = '0; picked = 1;
                end
        end
        ref_scan(cl);
        run_step(cl, 1'b0, 1'b0, -1, "timing");
        for (int k = 0; k < got_n; k++)
            if (got_cycle[k] != 3 * (k + 1)) mismatch("timing", $sformatf("winner %0d cycle", k + 1), got_cycle[k], 3 * (k + 1));
        if (done_cycle != 3 * pulses) mismatch("timing", "step_done cycle", done_cycle, 3 * pulses);
        #1; if (busy) mismatch("timing", "idle after step_done", busy, 0);

        // ---- 2. empty boundary ----
        cl = '0;
        ref_scan(cl);
        run_step(cl, 1'b0, 1'b0, -1, "empty");
        if (got_n != 0 || pulses != 1 || done_cycle != 3) mismatch("empty", "one empty winner at cycle 3", done_cycle, 3);

        // ---- 3. random steps ----
        reset_tables();
        for (int pi = 0; pi < WIDTH; pi++) dp_tbl[pi % BANKS][pi / BANKS] = (rnd() % 5 == 0) ? VW_INF : VW_W'(rnd() % 200);
        n_full = 0; n_short = 0;
        for (int s = 0; s < 300; s++) begin
            if (s % 50 == 49) begin
                reset_tables();
                for (int pi = 0; pi < WIDTH; pi++) dp_tbl[pi % BANKS][pi / BANKS] = (rnd() % 5 == 0) ? VW_INF : VW_W'(rnd() % 200);
            end
            cl = random_cluster((s % 3 == 0) ? 2 : 24);
            if (s % 3 == 0)
                for (int pi = 0; pi < WIDTH; pi++)
                    if (cl[pi]) begin
                        logic [DMAX-1:0] w;
                        w = avail_img[pi % BANKS][pi / BANKS];
                        for (int i = 0; i < DMAX; i++) if (rnd() % 12 != 0) w[i] = 1'b0;
                        set_avail(pi, w);
                    end
            ref_scan(cl);
            run_step(cl, 1'b1, (s % 5 == 0), -1, $sformatf("random %0d", s));
            if (exp_n == M) n_full++; else n_short++;
            // absorption: dp min-update for the winners' checks
            for (int k = 0; k < exp_n; k++)
                for (int i = 0; i < SLOTS; i++) begin
                    logic [INDEX_W-1:0] idx;
                    if (!f2c[exp_f[k]][i * (1 + INDEX_W)]) continue;
                    idx = f2c[exp_f[k]][i * (1 + INDEX_W) + 1 +: INDEX_W];
                    if (exp_vw[k] < dp_tbl[idx % BANKS][idx / BANKS]) dp_tbl[idx % BANKS][idx / BANKS] = exp_vw[k];
                end
        end
        $display("random steps: %0d full, %0d ended early", n_full, n_short);
        if (n_full < 20 || n_short < 20) mismatch("coverage", "full and early steps", n_full, n_short);

        // ---- 4. reset mid-step, then clean ----
        cl = random_cluster(24);
        ref_scan(cl);
        run_step(cl, 1'b0, 1'b0, 4, "reset step");
        #1; if (busy) mismatch("reset", "idle after reset", busy, 0);
        cl = random_cluster(24);
        ref_scan(cl);
        run_step(cl, 1'b1, 1'b0, -1, "after reset");

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_Scan: PASS");
        else $display("tb_Scan: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
