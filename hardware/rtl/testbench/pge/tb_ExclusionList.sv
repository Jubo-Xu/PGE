// tb_ExclusionList.sv - self-checking testbench for ExclusionList (mirror of
// emulator/tests/pge/test_exclusion_list.cpp).
//
// Reference: a software list of (offset, position) pairs; excluded(q) = OR of the
// one-hots at offset q plus the add in flight this cycle (bypass).  DEPTH=8
// DMAX=12 MAX_ENTRIES=3.  Adds land at the next edge, queries are checked between
// edges.  Directed table (one-hot as the set of positions), then 200 random steps:
//  step | action            | query offset | expected set
//   0   | (empty)           |     0..7     | {}
//   1   | add (2,5)         |     2 / 3    | {5} / {}
//   2   | add (2,0)         |      2       | {0,5}
//   3   | add (6,11)        |     6 / 0    | {11} / {}          full = 1
//   4   | step_start        |     2 / 6    | {} / {}            full = 0
//   5   | add (4,7) pending |     4 / 5    | {7} / {}           bypass
//   6   | (landed)          |      4       | {7}
//   7   | add (4,2) pending |      4       | {2,7}              bypass + stored
//   8   | rst               |      4       | {}
`timescale 1ns / 1ps

module tb_ExclusionList;

    localparam int DEPTH = 8, DMAX = 12, MAXE = 3;
    localparam int OFF_W = 3, P_W = 4;

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic             step_start, add_valid, full;
    logic [OFF_W-1:0] add_offset, q_offset;
    logic [P_W-1:0]   add_position;
    logic [DMAX-1:0]  excluded_word;

    ExclusionList #(.DEPTH(DEPTH), .DMAX(DMAX), .MAX_ENTRIES(MAXE)) dut (
        .clk(clk), .rst(rst), .step_start(step_start),
        .add_valid(add_valid), .add_offset(add_offset), .add_position(add_position),
        .q_offset(q_offset), .excluded_word(excluded_word), .full(full));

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

    // ---- software copy ----
    int model_off [MAXE];
    int model_pos [MAXE];
    int model_n;

    function automatic logic [DMAX-1:0] model_word(input int q,
                                                   input logic pend,
                                                   input int pend_off,
                                                   input int pend_pos);
        logic [DMAX-1:0] w;
        w = '0;
        for (int i = 0; i < model_n; i++)
            if (model_off[i] == q) w[model_pos[i]] = 1'b1;
        if (pend && pend_off == q) w[pend_pos] = 1'b1;
        return w;
    endfunction

    task automatic check_q(input int q, input logic [DMAX-1:0] exp_w, input string tag);
        q_offset = OFF_W'(q);
        #1;
        if (excluded_word !== exp_w)
            fail($sformatf("%s: q=%0d got %b exp %b", tag, q, excluded_word, exp_w));
    endtask

    task automatic add(input int off, input int pos);
        add_valid = 1'b1; add_offset = OFF_W'(off); add_position = P_W'(pos);
        @(posedge clk); #1;
        add_valid = 1'b0;
        model_off[model_n] = off; model_pos[model_n] = pos; model_n++;
    endtask

    task automatic start_step();
        step_start = 1'b1; @(posedge clk); #1; step_start = 1'b0;
        model_n = 0;
    endtask

    initial begin
        rnd_state = 32'h2026_1017;
        rst = 1'b0; step_start = 1'b0; add_valid = 1'b0;
        add_offset = '0; add_position = '0; q_offset = '0; model_n = 0;
        rst = 1'b1; repeat (2) @(posedge clk); #1; rst = 1'b0;

        // ---- step 0: empty ----
        for (int q = 0; q < DEPTH; q++) check_q(q, '0, "empty");
        if (full !== 1'b0) fail("empty: full should be 0");

        // ---- steps 1-3 ----
        add(2, 5);
        check_q(2, 12'b0000_0010_0000, "one entry, its offset");
        check_q(3, '0, "one entry, other offset");
        add(2, 0);
        check_q(2, 12'b0000_0010_0001, "two entries OR");
        add(6, 11);
        check_q(6, 12'b1000_0000_0000, "entry on 6");
        check_q(0, '0, "offset 0 untouched");
        if (full !== 1'b1) fail("full after MAX_ENTRIES adds");

        // ---- step 4: step_start clears ----
        start_step();
        check_q(2, '0, "step_start cleared 2");
        check_q(6, '0, "step_start cleared 6");
        if (full !== 1'b0) fail("step_start: not full");

        // ---- steps 5-7: bypass ----
        add_valid = 1'b1; add_offset = 3'd4; add_position = 4'd7;
        check_q(4, 12'b0000_1000_0000, "bypass: matching q");
        check_q(5, '0, "bypass: other q");
        @(posedge clk); #1; add_valid = 1'b0;
        model_off[model_n] = 4; model_pos[model_n] = 7; model_n++;
        check_q(4, 12'b0000_1000_0000, "stored after edge");
        add_valid = 1'b1; add_offset = 3'd4; add_position = 4'd2;
        check_q(4, 12'b0000_1000_0100, "bypass ORs with stored");
        @(posedge clk); #1; add_valid = 1'b0;
        model_off[model_n] = 4; model_pos[model_n] = 2; model_n++;

        // ---- step 8: rst clears ----
        rst = 1'b1; @(posedge clk); #1; rst = 1'b0; model_n = 0;
        check_q(4, '0, "rst cleared");
        if (full !== 1'b0) fail("rst: not full");

        // ---- random steps ----
        for (int s = 0; s < 200; s++) begin
            int n_adds;
            start_step();
            n_adds = rnd() % (MAXE + 1);
            for (int a = 0; a < n_adds; a++) begin
                int off, pos;
                off = rnd() % DEPTH; pos = rnd() % DMAX;
                add_valid = 1'b1; add_offset = OFF_W'(off); add_position = P_W'(pos);
                for (int qn = 0; qn < 3; qn++) begin
                    int q;
                    q = rnd() % DEPTH;
                    check_q(q, model_word(q, 1'b1, off, pos), $sformatf("random bypass s=%0d", s));
                end
                @(posedge clk); #1; add_valid = 1'b0;
                model_off[model_n] = off; model_pos[model_n] = pos; model_n++;
            end
            if (full !== (n_adds == MAXE)) fail($sformatf("random full s=%0d", s));
            for (int qn = 0; qn < 8; qn++) begin
                int q;
                q = rnd() % DEPTH;
                check_q(q, model_word(q, 1'b0, 0, 0), $sformatf("random query s=%0d", s));
            end
        end

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_ExclusionList: PASS");
        else $display("tb_ExclusionList: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
