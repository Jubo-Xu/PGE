// tb_ResetWalker.sv - self-checking testbench for ResetWalker (mirror of
// emulator/tests/pge/test_reset_walker.cpp).
//
// Reference: a walk writes offset c in cycle c (c = 0..DEPTH-1) with wr_valid and
// busy high exactly then and done in cycle DEPTH-1; a walk begins with a start
// pulse or with a reset (asynchronous: offset 0 shows in the rst cycle).  Three
// walkers of depth 1, 6, 16 share clock and reset, each driven in turn after its
// own reset pulse.  Cases per depth: the walk after reset, one started walk, back
// to back, one idle cycle between walks, reset mid-walk then a clean walk.
`timescale 1ns / 1ps

module tb_ResetWalker;

    localparam int N = 3;
    localparam int DEPTHS [N] = '{1, 6, 16};
    localparam int OFF_W = 4;    // widest ADDR_W among the instances

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic             start    [N];
    logic             wr_valid [N];
    logic [OFF_W-1:0] wr_offset[N];
    logic             busy     [N];
    logic             done     [N];

    logic [0:0] off1;
    logic [2:0] off6;
    logic [3:0] off16;

    ResetWalker #(.DEPTH(1)) dut1 (
        .clk(clk), .rst(rst), .start(start[0]), .wr_valid(wr_valid[0]),
        .wr_offset(off1), .busy(busy[0]), .done(done[0]));
    assign wr_offset[0] = {3'b000, off1};

    ResetWalker #(.DEPTH(6)) dut6 (
        .clk(clk), .rst(rst), .start(start[1]), .wr_valid(wr_valid[1]),
        .wr_offset(off6), .busy(busy[1]), .done(done[1]));
    assign wr_offset[1] = {1'b0, off6};

    ResetWalker #(.DEPTH(16)) dut16 (
        .clk(clk), .rst(rst), .start(start[2]), .wr_valid(wr_valid[2]),
        .wr_offset(off16), .busy(busy[2]), .done(done[2]));
    assign wr_offset[2] = off16;

    int errors = 0;

    // Report one mismatch with scalars only.
    task automatic mismatch(input string tag, input int c, input int got,
                            input int exp, input string what);
        errors++;
        if (errors < 20) begin
            $display("  MISMATCH %s c=%0d %s", tag, c, what);
            $display("           got %0d exp %0d", got, exp);
        end
    endtask

    task automatic check_idle(input int k, input string tag, input int c);
        #1;
        if (wr_valid[k] || busy[k] || done[k] || wr_offset[k] != '0)
            mismatch(tag, c, 0, 0, "idle");
    endtask

    // Check the outputs for the write of offset c of a depth-deep walk.
    task automatic check_write(input int k, input string tag, input int c, input int depth);
        int v_got, o_got, b_got, d_got;
        v_got = wr_valid[k]; o_got = wr_offset[k];
        b_got = busy[k];     d_got = done[k];
        if (v_got !== 1)                mismatch(tag, c, v_got, 1, "wr_valid");
        if (o_got !== c)                mismatch(tag, c, o_got, c, "wr_offset");
        if (b_got !== 1)                mismatch(tag, c, b_got, 1, "busy");
        if (d_got !== (c == depth - 1)) mismatch(tag, c, d_got, (c == depth - 1), "done");
    endtask

    // Run one walk; started drives a start pulse in cycle 0 (else the walk
    // is the one a reset left behind); optional reset at cycle reset_at.
    task automatic walk(input int k, input string tag, input int reset_at, input bit started);
        int  depth;
        bit  stopped;
        depth   = DEPTHS[k];
        stopped = 1'b0;
        for (int c = 0; c < depth; c++) begin
            if (stopped) continue;
            start[k] = started && (c == 0);
            rst      = (c == reset_at);
            #1;
            if (c != reset_at) check_write(k, tag, c, depth);
            else               check_write(k, {tag, " reset cycle"}, 0, depth);
            @(posedge clk); #1;
            if (c == reset_at) begin
                start[k] = 0; rst = 0;
                stopped = 1'b1;
            end
        end
        if (!stopped) begin
            start[k] = 0;
            check_idle(k, {tag, " after done"}, depth);
        end
    endtask

    task automatic run_depth(input int k);
        string nm;
        int    depth;
        depth = DEPTHS[k];
        nm = $sformatf("d%0d", depth);

        // ---- 0. the walk after reset, no start ----
        rst = 1; @(posedge clk); #1; rst = 0;
        walk(k, {nm, " after reset"}, -1, 0);

        // ---- 1. one started walk ----
        walk(k, {nm, " first"}, -1, 1);

        // ---- 2. back to back ----
        walk(k, {nm, " second"}, -1, 1);
        walk(k, {nm, " third"}, -1, 1);

        // ---- 3. one idle cycle between walks ----
        @(posedge clk);
        check_idle(k, {nm, " idle gap"}, -1);
        walk(k, {nm, " after gap"}, -1, 1);

        // ---- 4. reset mid-walk: fresh walk from 0, then a clean started walk ----
        if (depth > 1) begin
            walk(k, {nm, " interrupted"}, depth / 2, 1);
            walk(k, {nm, " restarted by reset"}, -1, 0);
            walk(k, {nm, " after interrupt"}, -1, 1);
        end
    endtask

    initial begin
        for (int k = 0; k < N; k++) start[k] = 0;
        rst = 0;
        rst = 1; repeat (2) @(posedge clk); #1; rst = 0;

        for (int k = 0; k < N; k++) run_depth(k);

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_ResetWalker: PASS");
        else $display("tb_ResetWalker: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
