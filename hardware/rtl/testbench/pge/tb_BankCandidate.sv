// tb_BankCandidate.sv - self-checking testbench for BankCandidate (mirror of
// emulator/tests/pge/test_bank_candidate.cpp).
//
// Bank from bc_base / bc_fault / bc_weight.mem (gen_bank_candidate_mems.py); the
// tb reads the same files and computes the reference (eligible = available &
// ~excluded, lowest set bit wins, vw = sat_add(dp, widen(weight))).  DEPTH=8
// DMAX=12 FID_W=10 W_W=8 VW_W=10; outputs show two edges after the drive.  Cases:
// every check available, random words, saturation / infinities, back-to-back
// stream with marker, reset mid-stream, dp cache (sweep 2 with garbage real dp).
`timescale 1ns / 1ps

module tb_BankCandidate;

    localparam int DEPTH = 8, DMAX = 12, FID_W = 10, W_W = 8, VW_W = 10;
    localparam int ENTRIES = 27;                 // from gen_bank_candidate_mems.py
    localparam int OFF_W = 3, ADDR_W = 5;
    localparam logic [W_W-1:0]  W_INF  = '1;
    localparam logic [VW_W-1:0] VW_INF = '1;
    localparam logic [VW_W-1:0] VW_MAX = VW_INF - 1'b1;

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic             in_valid, in_last, use_cache, cand_valid, out_last;
    logic [OFF_W-1:0] in_offset, rd_offset;
    logic [DMAX-1:0]  available_word, excluded_word;
    logic [VW_W-1:0]  dp_word, cand_vw;
    logic [FID_W-1:0] cand_fault;

    BankCandidate #(.DEPTH(DEPTH), .DMAX(DMAX), .ENTRIES(ENTRIES), .FID_W(FID_W),
                    .W_W(W_W), .VW_W(VW_W),
                    .BASE_FILE("bc_base.mem"), .FAULT_FILE("bc_fault.mem"),
                    .WEIGHT_FILE("bc_weight.mem")) dut (
        .clk(clk), .rst(rst),
        .in_valid(in_valid), .in_offset(in_offset), .in_last(in_last),
        .use_cache(use_cache), .rd_offset(rd_offset),
        .available_word(available_word), .dp_word(dp_word),
        .excluded_word(excluded_word),
        .cand_valid(cand_valid), .cand_vw(cand_vw), .cand_fault(cand_fault),
        .out_last(out_last));

    // ---- the testbench's copy of the bank ----
    logic [ADDR_W-1:0] base   [DEPTH];
    logic [FID_W-1:0]  fault  [ENTRIES];
    logic [W_W-1:0]    weight [ENTRIES];
    logic [3:0]        degree [DEPTH];

    int errors = 0;

    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    task automatic fail(input string what);
        errors++;
        if (errors < 20) $display("  MISMATCH %s", what);
    endtask

    // ---- reference ----
    typedef struct packed {
        logic             valid;
        logic [VW_W-1:0]  vw;
        logic [FID_W-1:0] fault;
        logic             last;
    } exp_t;

    function automatic logic [VW_W-1:0] widen(input logic [W_W-1:0] w);
        return (w == W_INF) ? VW_INF : VW_W'(w);
    endfunction

    function automatic logic [VW_W-1:0] sat_add(input logic [VW_W-1:0] a,
                                                 input logic [VW_W-1:0] b);
        logic [VW_W:0] s;
        s = {1'b0, a} + {1'b0, b};
        if (a == VW_INF || b == VW_INF) return VW_INF;
        return (s > {1'b0, VW_MAX}) ? VW_MAX : s[VW_W-1:0];
    endfunction

    function automatic exp_t reference(input logic             valid,
                                       input logic [OFF_W-1:0] off,
                                       input logic [DMAX-1:0]  avail,
                                       input logic [DMAX-1:0]  excl,
                                       input logic [VW_W-1:0]  dp,
                                       input logic             last);
        exp_t e;
        logic [DMAX-1:0] elig;
        int p;
        e = '{valid: 1'b0, vw: '0, fault: '0, last: last};
        if (!valid) return e;
        elig = avail & ~excl;
        if (elig == '0) return e;
        p = -1;
        for (int k = DMAX - 1; k >= 0; k--) if (elig[k]) p = k;   // lowest set bit
        e.valid = 1'b1;
        e.fault = fault[base[off] + p];
        e.vw    = sat_add(dp, widen(weight[base[off] + p]));
        return e;
    endfunction

    function automatic logic [DMAX-1:0] avail_of(input logic [OFF_W-1:0] off);
        return DMAX'((1 << degree[off]) - 1);
    endfunction

    // ---- 2-deep expected delay line ----
    exp_t q0, q1;      // q0 shows now, q1 next cycle
    exp_t cleared;

    // drive one cycle, cross the edge, check the output against two edges ago
    task automatic step(input logic             valid,
                        input logic [OFF_W-1:0] off,
                        input logic [DMAX-1:0]  avail,
                        input logic [DMAX-1:0]  excl,
                        input logic [VW_W-1:0]  dp,
                        input logic             last,
                        input logic             cache,
                        input logic             r,
                        input string            tag);
        exp_t e;
        e = reference(valid, off, avail, excl, dp, last);
        in_valid = valid; in_offset = off; available_word = avail;
        excluded_word = excl; dp_word = dp; in_last = last; use_cache = cache;
        rst = r;
        @(posedge clk); #1;
        // shift: q1 is now visible, the new item after one more edge
        q0 = q1; q1 = e;
        if (r) begin q0 = cleared; q1 = cleared; end    // async reset wipes both registers
        if (cand_valid !== q0.valid) fail($sformatf("%s: cand_valid %0d exp %0d", tag, cand_valid, q0.valid));
        if (cand_vw    !== (q0.valid ? q0.vw : '0)) fail($sformatf("%s: cand_vw %0d exp %0d", tag, cand_vw, q0.vw));
        if (cand_fault !== (q0.valid ? q0.fault : '0)) fail($sformatf("%s: cand_fault %0d exp %0d", tag, cand_fault, q0.fault));
        if (out_last   !== q0.last) fail($sformatf("%s: out_last %0d exp %0d", tag, out_last, q0.last));
        rst = 1'b0;
    endtask

    task automatic idle(input int n);
        repeat (n) step(1'b0, '0, '0, '0, '0, 1'b0, 1'b0, 1'b0, "idle");
    endtask

    logic [OFF_W-1:0] off;
    logic [DMAX-1:0]  av, ex;
    logic [VW_W-1:0]  dp;
    int fin_off, fin_p, inf_off, inf_p;

    initial begin
        rnd_state = 32'h2026_1016;
        cleared = '{valid: 1'b0, vw: '0, fault: '0, last: 1'b0};
        q0 = cleared; q1 = cleared;
        $readmemb("bc_base.mem",   base);
        $readmemb("bc_fault.mem",  fault);
        $readmemb("bc_weight.mem", weight);
        $readmemb("bc_degree.mem", degree);

        in_valid = 0; in_offset = 0; in_last = 0; use_cache = 0;
        available_word = '0; excluded_word = '0; dp_word = '0; rst = 1'b0;
        rst = 1'b1; repeat (2) @(posedge clk); #1; rst = 1'b0;
        idle(3);

        // ---- 1. every check, all available ----
        for (int o = 0; o < DEPTH; o++)
            step(1'b1, OFF_W'(o), avail_of(OFF_W'(o)), '0, 10'd7, 1'b0, 1'b0, 1'b0,
                 $sformatf("all available off=%0d", o));
        idle(2);

        // ---- 2. random words ----
        for (int t = 0; t < 400; t++) begin
            off = OFF_W'(rnd() % DEPTH);
            av  = DMAX'(rnd()) & avail_of(off);
            ex  = (t % 7 == 0) ? '1 : DMAX'(rnd());
            dp  = VW_W'(rnd() % (VW_INF + 1));
            step(1'b1, off, av, ex, dp, 1'b0, 1'b0, 1'b0, $sformatf("random %0d", t));
        end
        idle(2);

        // ---- 3. arithmetic: find a finite and an infinite first entry ----
        fin_off = -1; inf_off = -1;
        for (int o = 0; o < DEPTH; o++)
            for (int k = 0; k < degree[o]; k++) begin
                if (weight[base[o] + k] != W_INF && fin_off < 0) begin fin_off = o; fin_p = k; end
                if (weight[base[o] + k] == W_INF && inf_off < 0) begin inf_off = o; inf_p = k; end
            end
        if (fin_off >= 0) begin
            step(1'b1, OFF_W'(fin_off), DMAX'(1) << fin_p, '0, VW_MAX - 1, 1'b0, 1'b0, 1'b0, "saturation");
            step(1'b1, OFF_W'(fin_off), DMAX'(1) << fin_p, '0, VW_INF,     1'b0, 1'b0, 1'b0, "dp infinity");
            step(1'b1, OFF_W'(fin_off), DMAX'(1) << fin_p, '0, '0,         1'b0, 1'b0, 1'b0, "widen finite");
        end else fail("test data has no finite weight");
        if (inf_off >= 0)
            step(1'b1, OFF_W'(inf_off), DMAX'(1) << inf_p, '0, 10'd3, 1'b0, 1'b0, 1'b0, "weight infinity");
        else fail("test data has no infinite weight");
        idle(2);

        // ---- 4 & 5. stream with marker, then with a reset at t=17 ----
        for (int pass = 0; pass < 2; pass++) begin
            for (int t = 0; t < 40; t++) begin
                logic valid, last, r;
                valid = (rnd() % 5) != 0;
                off = OFF_W'(rnd() % DEPTH);
                av  = DMAX'(rnd()) & avail_of(off);
                ex  = DMAX'(rnd());
                dp  = VW_W'(rnd() % 300);
                last = (t % 6 == 5) || (pass == 1 && (t == 16 || t == 17));
                r    = (pass == 1) && (t == 17);
                step(valid, off, av, ex, dp, last, 1'b0, r, $sformatf("stream pass=%0d t=%0d", pass, t));
            end
            idle(3);
        end

        // ---- 6. dp cache ----
        for (int o = 0; o < DEPTH; o++)
            step(1'b1, OFF_W'(o), avail_of(OFF_W'(o)), '0, VW_W'(10 + o), 1'b0, 1'b0, 1'b0,
                 $sformatf("cache fill off=%0d", o));
        idle(2);
        for (int o = 0; o < DEPTH; o++)
            if (dut.u_cache.mem[o] !== VW_W'(10 + o))
                fail($sformatf("cache off=%0d holds %0d exp %0d", o, dut.u_cache.mem[o], 10 + o));
        // sweep 2: real dp garbage, use_cache high -> expect 10+o
        for (int o = 0; o < DEPTH; o++) begin
            exp_t e;
            e = reference(1'b1, OFF_W'(o), avail_of(OFF_W'(o)), '0, VW_W'(10 + o), 1'b0);
            in_valid = 1; in_offset = OFF_W'(o); available_word = avail_of(OFF_W'(o));
            excluded_word = '0; dp_word = 10'd999; in_last = 0; use_cache = 1;
            @(posedge clk); #1;
            in_valid = 0;
            @(posedge clk); #1;
            if (cand_valid !== e.valid || cand_vw !== (e.valid ? e.vw : '0) || cand_fault !== (e.valid ? e.fault : '0))
                fail($sformatf("cached dp off=%0d: got valid=%0d vw=%0d fault=%0d", o, cand_valid, cand_vw, cand_fault));
            @(posedge clk); #1;
        end
        if (dut.u_cache.mem[2] !== 10'd12) fail("cache written while use_cache high");
        in_valid = 0; in_offset = 3'd2; dp_word = 10'd555; use_cache = 0;
        @(posedge clk); #1;
        if (dut.u_cache.mem[2] !== 10'd12) fail("cache written while in_valid low");

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_BankCandidate: PASS");
        else $display("tb_BankCandidate: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
