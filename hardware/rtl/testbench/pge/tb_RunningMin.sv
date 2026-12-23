// tb_RunningMin.sv - self-checking testbench for RunningMin (mirror of
// emulator/tests/pge/test_running_min.cpp).
//
// Reference: per sweep the minimum by (vw, fault) over valid candidates; fetch
// pulses exactly when the running minimum changes.  VW_W=16 FID_W=12.  A
// candidate is driven between edges; fetch_valid is checked #1 later, winner_*
// #1 after the edge.  Directed table (fetch before the edge, wv/found after),
// then 300 random back-to-back sweeps and a reset mid-sweep:
//  step | cand (valid,vw,fault) | last | fetch | wv found vw fault | note
//   0   |   1, 50,  7           |  0   |   1   |  0  -   -   -      | first cand
//   1   |   0,  0,  0           |  1   |   0   |  1  1  50   7      | marker
//   2   |   0,  0,  0           |  0   |   0   |  0  -   -   -      | idle
//   3   |   1, 90,  1           |  0   |   1   |  0                 |
//   4   |   1, 60,  2           |  0   |   1   |  0                 | decrease
//   5   |   1, 70,  3           |  0   |   0   |  0                 | increase
//   6   |   1, 60,  9           |  0   |   0   |  0                 | tie, larger id
//   7   |   1, 10,  4           |  0   |   1   |  0                 | decrease
//   8   |   0,  0,  0           |  1   |   0   |  1  1  10   4      | marker
//   9   |   1, 33,500           |  0   |   1   |  0                 |
//  10   |   1, 33, 20           |  0   |   1   |  0                 | tie, smaller id
//  11   |   1, 33, 21           |  0   |   0   |  0                 | tie, larger id
//  12   |   0,  0,  0           |  1   |   0   |  1  1  33  20      | marker
//  13   |   1, 40,  8           |  0   |   1   |  0                 |
//  14   |   1,  5,  9           |  1   |   1   |  1  1   5   9      | winner IN marker cycle
//  15   |   0,  0,  0           |  1   |   0   |  1  0   0   0      | empty sweep
//  16   |   0,  1,  1           |  1   |   0   |  1  0   0   0      | invalid cand ignored
`timescale 1ns / 1ps

module tb_RunningMin;

    localparam int VW_W = 16, FID_W = 12;

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic             cand_valid, in_last, fetch_valid, winner_valid, winner_found;
    logic [VW_W-1:0]  cand_vw, winner_vw;
    logic [FID_W-1:0] cand_fault, fetch_fault, winner_fault;

    RunningMin #(.VW_W(VW_W), .FID_W(FID_W)) dut (
        .clk(clk), .rst(rst),
        .cand_valid(cand_valid), .cand_vw(cand_vw), .cand_fault(cand_fault),
        .in_last(in_last), .fetch_valid(fetch_valid), .fetch_fault(fetch_fault),
        .winner_valid(winner_valid), .winner_found(winner_found),
        .winner_vw(winner_vw), .winner_fault(winner_fault));

    int errors = 0;

    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    task automatic mismatch(input string tag, input string what,
                            input int got, input int exp);
        errors++;
        if (errors < 20) $display("  MISMATCH %s: %s got %0d exp %0d", tag, what, got, exp);
    endtask

    // Drive one cycle and check fetch before, winner after the edge.
    task automatic cycle(input logic             v,
                         input logic [VW_W-1:0]  vw,
                         input logic [FID_W-1:0] f,
                         input logic             last,
                         input logic             exp_fetch,
                         input logic             exp_wv,
                         input logic             exp_found,
                         input logic [VW_W-1:0]  exp_vw,
                         input logic [FID_W-1:0] exp_f,
                         input string            tag);
        logic             g_fv, g_wv, g_wf;
        logic [FID_W-1:0] g_ff, g_wfault;
        logic [VW_W-1:0]  g_wvw;
        cand_valid = v; cand_vw = vw; cand_fault = f; in_last = last;
        #1;
        g_fv = fetch_valid; g_ff = fetch_fault;
        if (g_fv !== exp_fetch) mismatch(tag, "fetch_valid", g_fv, exp_fetch);
        if (g_ff !== (exp_fetch ? f : '0)) mismatch(tag, "fetch_fault", g_ff, exp_fetch ? f : 0);
        @(posedge clk); #1;
        g_wv = winner_valid; g_wf = winner_found; g_wvw = winner_vw; g_wfault = winner_fault;
        if (g_wv !== exp_wv) mismatch(tag, "winner_valid", g_wv, exp_wv);
        if (g_wf !== (exp_wv & exp_found)) mismatch(tag, "winner_found", g_wf, exp_wv & exp_found);
        if (g_wvw !== ((exp_wv & exp_found) ? exp_vw : '0)) mismatch(tag, "winner_vw", g_wvw, exp_vw);
        if (g_wfault !== ((exp_wv & exp_found) ? exp_f : '0)) mismatch(tag, "winner_fault", g_wfault, exp_f);
    endtask

    initial begin
        rnd_state = 32'h2026_1018;
        cand_valid = 0; cand_vw = '0; cand_fault = '0; in_last = 0; rst = 0;
        rst = 1; repeat (2) @(posedge clk); #1; rst = 0;

        // ---- directed table ----
        cycle(1, 16'd50, 12'd7,   0, 1, 0, 0, 16'd0,  12'd0,  "step0");
        cycle(0, 16'd0,  12'd0,   1, 0, 1, 1, 16'd50, 12'd7,  "step1 marker");
        cycle(0, 16'd0,  12'd0,   0, 0, 0, 0, 16'd0,  12'd0,  "step2 idle");
        cycle(1, 16'd90, 12'd1,   0, 1, 0, 0, 16'd0,  12'd0,  "step3");
        cycle(1, 16'd60, 12'd2,   0, 1, 0, 0, 16'd0,  12'd0,  "step4 decrease");
        cycle(1, 16'd70, 12'd3,   0, 0, 0, 0, 16'd0,  12'd0,  "step5 increase");
        cycle(1, 16'd60, 12'd9,   0, 0, 0, 0, 16'd0,  12'd0,  "step6 tie larger id");
        cycle(1, 16'd10, 12'd4,   0, 1, 0, 0, 16'd0,  12'd0,  "step7 decrease");
        cycle(0, 16'd0,  12'd0,   1, 0, 1, 1, 16'd10, 12'd4,  "step8 marker");
        cycle(1, 16'd33, 12'd500, 0, 1, 0, 0, 16'd0,  12'd0,  "step9");
        cycle(1, 16'd33, 12'd20,  0, 1, 0, 0, 16'd0,  12'd0,  "step10 tie smaller id");
        cycle(1, 16'd33, 12'd21,  0, 0, 0, 0, 16'd0,  12'd0,  "step11 tie larger id");
        cycle(0, 16'd0,  12'd0,   1, 0, 1, 1, 16'd33, 12'd20, "step12 marker");
        cycle(1, 16'd40, 12'd8,   0, 1, 0, 0, 16'd0,  12'd0,  "step13");
        cycle(1, 16'd5,  12'd9,   1, 1, 1, 1, 16'd5,  12'd9,  "step14 winner in marker cycle");
        cycle(0, 16'd0,  12'd0,   1, 0, 1, 0, 16'd0,  12'd0,  "step15 empty sweep");
        cycle(0, 16'd1,  12'd1,   1, 0, 1, 0, 16'd0,  12'd0,  "step16 invalid cand ignored");

        // ---- random back-to-back sweeps ----
        for (int s = 0; s < 300; s++) begin
            int n;
            logic bv;
            logic [VW_W-1:0] bw;
            logic [FID_W-1:0] bf;
            n = rnd() % 6;
            bv = 0; bw = '0; bf = '0;
            for (int t = 0; t <= n; t++) begin
                logic v, last, rep;
                logic [VW_W-1:0] vw;
                logic [FID_W-1:0] f;
                last = (t == n);
                v  = (rnd() % 4) != 0;
                vw = (s % 3 == 0) ? VW_W'(rnd() % 3) : VW_W'(rnd() % 1000);
                f  = FID_W'(rnd() % 64);
                rep = v && (!bv || vw < bw || (vw == bw && f < bf));
                if (rep) begin bv = 1; bw = vw; bf = f; end
                cycle(v, vw, f, last, rep, last, bv, bw, bf, $sformatf("random s=%0d t=%0d", s, t));
            end
        end

        // ---- reset mid-sweep ----
        cycle(1, 16'd2, 12'd2, 0, 1, 0, 0, 16'd0, 12'd0, "before reset");
        rst = 1; @(posedge clk); #1; rst = 0;
        cycle(1, 16'd9, 12'd9, 0, 1, 0, 0, 16'd0, 12'd0, "after reset: 9 is new best");
        cycle(0, 16'd0, 12'd0, 1, 0, 1, 1, 16'd9, 12'd9, "after reset: winner 9 not 2");

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_RunningMin: PASS");
        else $display("tb_RunningMin: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
