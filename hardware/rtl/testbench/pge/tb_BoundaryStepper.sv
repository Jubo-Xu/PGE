// tb_BoundaryStepper.sv - self-checking testbench for BoundaryStepper (mirror of
// emulator/tests/pge/test_boundary_stepper.cpp).
//
// Reference: per bank the ascending offsets of the mask; cycle c of a sweep issues
// every bank's c-th offset, last_issue when the longest bank finishes.  BANKS=8
// DEPTH=6; outputs checked #1 after the drive (combinational issue).  Cases: empty
// boundary, single check, one full bank, 200 random masks back to back, reset
// mid-sweep then a clean sweep.
`timescale 1ns / 1ps

module tb_BoundaryStepper;

    localparam int B = 8, D = 6, W = B * D, ADDR_W = 3;

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic                     sweep_start, last_issue, busy;
    logic [W-1:0]             boundary_mask;
    logic [B-1:0]             issue_valid;
    logic [B-1:0][ADDR_W-1:0] issue_offset;

    BoundaryStepper #(.BANKS(B), .DEPTH(D)) dut (
        .clk(clk), .rst(rst), .sweep_start(sweep_start),
        .boundary_mask(boundary_mask), .issue_valid(issue_valid),
        .issue_offset(issue_offset), .last_issue(last_issue), .busy(busy));

    int errors = 0;

    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    // Reference: ref_off[b][k] = k-th ascending offset of bank b; ref_n[b] = count.
    // Scalars only when formatting and no early `return` in task loops (XSim crashes).
    logic [ADDR_W-1:0] ref_off [B][D];
    int                ref_n   [B];
    int                ref_len;

    task automatic build_ref(input logic [W-1:0] m);
        ref_len = 0;
        for (int b = 0; b < B; b++) begin
            ref_n[b] = 0;
            for (int o = 0; o < D; o++)
                if (m[o * B + b]) begin ref_off[b][ref_n[b]] = ADDR_W'(o); ref_n[b]++; end
            if (ref_n[b] > ref_len) ref_len = ref_n[b];
        end
        if (ref_len == 0) ref_len = 1;      // empty: one marker cycle
    endtask

    // Report one mismatch with scalars only.
    task automatic mismatch(input string tag, input int c, input int b,
                            input int got, input int exp, input string what);
        errors++;
        if (errors < 20) begin
            $display("  MISMATCH %s c=%0d bank=%0d %s", tag, c, b, what);
            $display("           got %0d exp %0d", got, exp);
        end
    endtask

    // Run one sweep from sweep_start; optional reset at cycle reset_at.
    task automatic sweep(input logic [W-1:0] m, input string tag, input int reset_at);
        logic              done;
        logic              v_got;
        logic [ADDR_W-1:0] o_got, o_exp;
        build_ref(m);
        done = 1'b0;
        for (int c = 0; c < ref_len; c++) begin
            if (done) continue;
            sweep_start = (c == 0);
            boundary_mask = (c == 0) ? m : '0;
            rst = (c == reset_at);
            #1;
            if (reset_at >= 0 && c >= reset_at) begin
                @(posedge clk); #1;
                if (busy || last_issue || issue_valid != '0)
                    mismatch(tag, c, -1, 0, 0, "idle after reset");
                sweep_start = 0; rst = 0;
                done = 1'b1;
            end else begin
                for (int b = 0; b < B; b++) begin
                    v_got = issue_valid[b];
                    o_got = issue_offset[b];
                    o_exp = (c < ref_n[b]) ? ref_off[b][c] : '0;
                    if (v_got !== (c < ref_n[b]))
                        mismatch(tag, c, b, v_got, (c < ref_n[b]), "issue_valid");
                    if (o_got !== o_exp)
                        mismatch(tag, c, b, o_got, o_exp, "issue_offset");
                end
                if (!busy) mismatch(tag, c, -1, busy, 1, "busy");
                if (last_issue !== (c == ref_len - 1))
                    mismatch(tag, c, -1, last_issue, (c == ref_len - 1), "last_issue");
                @(posedge clk); #1;
            end
        end
        if (!done) begin
            sweep_start = 0; boundary_mask = '0;
            #1;
            if (busy || last_issue || issue_valid != '0)
                mismatch(tag, ref_len, -1, 0, 0, "idle after last_issue");
        end
    endtask

    logic [W-1:0] m;

    initial begin
        rnd_state = 32'h2026_1017;
        sweep_start = 0; boundary_mask = '0; rst = 0;
        rst = 1; repeat (2) @(posedge clk); #1; rst = 0;

        // ---- 1. empty ----
        sweep('0, "empty", -1);

        // ---- 2. single: bank 3 offset 4 ----
        m = '0; m[4 * B + 3] = 1'b1;
        sweep(m, "single", -1);

        // ---- 3. one long bank ----
        m = '0;
        for (int o = 0; o < D; o++) m[o * B + 5] = 1'b1;
        m[0 * B + 1] = 1'b1; m[2 * B + 7] = 1'b1;
        sweep(m, "long bank", -1);

        // ---- 4. random back to back ----
        for (int s = 0; s < 200; s++) begin
            int density;
            density = 1 + rnd() % 4;
            for (int i = 0; i < W; i++) m[i] = (rnd() % 8) < density;
            sweep(m, $sformatf("random s=%0d", s), -1);
        end

        // ---- 5. reset mid-sweep, then clean ----
        m = '0;
        for (int o = 0; o < D; o++) m[o * B + 2] = 1'b1;
        sweep(m, "reset sweep", 2);
        m = '0; m[1 * B + 0] = 1'b1; m[3 * B + 0] = 1'b1; m[0 * B + 6] = 1'b1;
        sweep(m, "after reset", -1);

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_BoundaryStepper: PASS");
        else $display("tb_BoundaryStepper: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
