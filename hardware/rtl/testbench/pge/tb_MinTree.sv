// tb_MinTree.sv - self-checking testbench for MinTree.
//
// Five instances share the stimulus: STAGES = 0..4 at BANKS=16 (LEVELS = 4).
// Reference = a loop over valid inputs taking the smallest (vw, fault) pair; each
// registered instance must equal it delayed by exactly STAGES cycles, marker
// included (checked #1 after each edge).  Cases: no valid input, single input,
// ties on vw (the smaller fault id wins), an invalid input with the smallest
// pair, randomised stream with forced ties and markers, reset mid-stream.
`timescale 1ns / 1ps

module tb_MinTree;

    localparam int B     = 16;
    localparam int VW_W  = 16;
    localparam int FID_W = 12;
    localparam int NINST = 5;                    // STAGES 0..4

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic [B-1:0]            cand_valid;
    logic [B-1:0][VW_W-1:0]  cand_vw;
    logic [B-1:0][FID_W-1:0] cand_fault;
    logic                    in_last;

    logic             min_valid [NINST];
    logic [VW_W-1:0]  min_vw    [NINST];
    logic [FID_W-1:0] min_fault [NINST];
    logic             out_last  [NINST];

    genvar s;
    generate
        for (s = 0; s < NINST; s++) begin : g_inst
            MinTree #(.BANKS(B), .STAGES(s), .VW_W(VW_W), .FID_W(FID_W)) dut (
                .clk(clk), .rst(rst),
                .cand_valid(cand_valid), .cand_vw(cand_vw),
                .cand_fault(cand_fault), .in_last(in_last),
                .min_valid(min_valid[s]), .min_vw(min_vw[s]),
                .min_fault(min_fault[s]), .out_last(out_last[s]));
        end
    endgenerate

    int errors = 0;

    // Local xorshift PRNG (XSim rejects seeded $urandom; identical stimulus
    // in Verilator and XSim).
    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    // ---- reference: minimum by (vw, fault) over valid inputs ----
    typedef struct packed {
        logic             valid;
        logic [VW_W-1:0]  vw;
        logic [FID_W-1:0] fault;
        logic             last;
    } exp_t;

    function automatic exp_t reference(input logic [B-1:0] v,
                                       input logic [B-1:0][VW_W-1:0] w,
                                       input logic [B-1:0][FID_W-1:0] f,
                                       input logic last);
        exp_t r;
        r = '{valid: 1'b0, vw: '0, fault: '0, last: last};
        for (int b = 0; b < B; b++) begin
            if (!v[b]) continue;
            if (!r.valid || w[b] < r.vw || (w[b] == r.vw && f[b] < r.fault))
                r = '{valid: 1'b1, vw: w[b], fault: f[b], last: last};
        end
        return r;
    endfunction

    // ---- expected-value delay line per instance ----
    // q[s][d] = what instance s shows d cycles from now; "cleared" = after reset
    exp_t q [NINST][NINST];
    exp_t cleared;

    task automatic fail(input string what);
        errors++;
        if (errors < 20) $display("  MISMATCH %s", what);
    endtask

    // drive one set (reset `r` at the same edge), cross the edge, check every instance
    task automatic step(input logic [B-1:0] v,
                        input logic [B-1:0][VW_W-1:0] w,
                        input logic [B-1:0][FID_W-1:0] f,
                        input logic last,
                        input logic r,
                        input string tag);
        exp_t e;
        e = reference(v, w, f, last);
        cand_valid = v; cand_vw = w; cand_fault = f; in_last = last;
        rst = r;
        @(posedge clk); #1;
        // advance the delay lines: instance k shows a set driven before this edge
        // after k-1 more edges (depth k-1); reset wipes every registered instance
        for (int k = 0; k < NINST; k++) begin
            for (int d = 0; d < NINST - 1; d++) q[k][d] = q[k][d+1];
            q[k][(k > 0) ? k - 1 : 0] = e;
            if (r) for (int d = 0; d < k; d++) q[k][d] = cleared;
        end
        for (int k = 0; k < NINST; k++) begin
            if (min_valid[k] !== q[k][0].valid)
                fail($sformatf("%s: STAGES=%0d min_valid %0d exp %0d", tag, k, min_valid[k], q[k][0].valid));
            if (min_vw[k] !== (q[k][0].valid ? q[k][0].vw : '0))
                fail($sformatf("%s: STAGES=%0d min_vw", tag, k));
            if (min_fault[k] !== (q[k][0].valid ? q[k][0].fault : '0))
                fail($sformatf("%s: STAGES=%0d min_fault", tag, k));
            if (out_last[k] !== q[k][0].last)
                fail($sformatf("%s: STAGES=%0d out_last %0d exp %0d", tag, k, out_last[k], q[k][0].last));
        end
        rst = 1'b0;
    endtask

    logic [B-1:0]            v;
    logic [B-1:0][VW_W-1:0]  w;
    logic [B-1:0][FID_W-1:0] f;

    initial begin
        rnd_state = 32'h2026_1015;
        cleared = '{valid: 1'b0, vw: '0, fault: '0, last: 1'b0};
        for (int k = 0; k < NINST; k++)
            for (int d = 0; d < NINST; d++) q[k][d] = cleared;
        cand_valid = '0; cand_vw = '0; cand_fault = '0; in_last = 1'b0;
        rst = 1'b0;

        // reset, then idle cycles until every delay line is settled
        rst = 1'b1; repeat (2) @(posedge clk); #1; rst = 1'b0;
        repeat (NINST) step('0, '0, '0, 1'b0, 1'b0, "idle");

        // ---- 1. no valid input ----
        repeat (NINST) step('0, '0, '0, 1'b0, 1'b0, "no valid");

        // ---- 2. single valid input ----
        v = '0; w = '0; f = '0;
        v[7] = 1'b1; w[7] = 16'hFFFF; f[7] = 12'd4000;
        repeat (NINST) step(v, w, f, 1'b0, 1'b0, "single");

        // ---- 3. ties on vw: banks 2, 9, 13 at vw 42, ids 300/17/1200 -> 17 ----
        v = '0; w = '0; f = '0;
        v[2] = 1'b1; v[9] = 1'b1; v[13] = 1'b1;
        w[2] = 16'd42; w[9] = 16'd42; w[13] = 16'd42;
        f[2] = 12'd300; f[9] = 12'd17; f[13] = 12'd1200;
        repeat (NINST) step(v, w, f, 1'b0, 1'b0, "tie");

        // ---- 4. an invalid input carrying the smallest pair never wins ----
        w[0] = 16'd1; f[0] = 12'd0;              // v[0] stays 0
        repeat (NINST) step(v, w, f, 1'b1, 1'b0, "invalid never wins");

        // ---- 5. randomised stream, new set every cycle ----
        for (int t = 0; t < 400; t++) begin
            for (int b = 0; b < B; b++) begin
                v[b] = (rnd() % 4) != 0;
                w[b] = (t % 3 == 0) ? VW_W'(rnd() % 4) : VW_W'(rnd() % 65536);
                f[b] = FID_W'(rnd() % 4096);
            end
            step(v, w, f, (t % 5 == 0), 1'b0, $sformatf("random %0d", t));
        end

        // ---- 6. reset in the middle of a stream ----
        for (int t = 0; t < 40; t++) begin
            for (int b = 0; b < B; b++) begin
                v[b] = 1'b1;
                w[b] = VW_W'(rnd() % 100);
                f[b] = FID_W'(rnd() % 50);
            end
            step(v, w, f, (t == 5 || t == 11 || t == 12 || t == 20), (t == 12), $sformatf("reset stream %0d", t));   // markers IN FLIGHT at the reset edge
        end

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_MinTree: PASS");
        else $display("tb_MinTree: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
