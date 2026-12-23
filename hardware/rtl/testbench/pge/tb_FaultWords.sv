// tb_FaultWords.sv - self-checking testbench for FaultWords (mirror of
// emulator/tests/pge/test_fault_words.cpp).
//
// Tables from fw_checks / fw_positions / fw_info.mem (gen_fault_words_mems.py:
// 3f+1, 5f+2, 7f+3 masked to width).  N_FAULT=20 CHECKS_BITS=14 POSITIONS_BITS=9
// INFO_BITS=6.  A request is driven between edges; the words are checked #1 after
// the next edge and in every later idle cycle.  Directed table, then 400 random
// cycles against a model, then a reset followed by a request:
//  step | fetch (valid, fault) | word_valid | word_fault | note
//   0   |  0, -                |     0      |     -      | after reset: nothing
//   1   |  1, 4                |     1      |     4      | live the cycle after
//   2-6 |  0, -                |     1      |     4      | held
//   7   |  1, 11               |     1      |    11      | replaced
//   8   |  0, -                |     1      |    11      | held
//   9-14|  1, 0..5             |     1      |   0..5     | back to back
//   15  |  0, -                |     1      |     5      | last of the burst
`timescale 1ns / 1ps

module tb_FaultWords;

    localparam int NF = 20, CB = 14, PB = 9, IB = 6, FID_W = 5;

    logic clk;
    logic rst;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic             fetch_valid, word_valid;
    logic [FID_W-1:0] fetch_fault, word_fault;
    logic [CB-1:0]    word_checks;
    logic [PB-1:0]    word_positions;
    logic [IB-1:0]    word_info;

    FaultWords #(.N_FAULT(NF), .CHECKS_BITS(CB), .POSITIONS_BITS(PB), .INFO_BITS(IB),
                 .CHECKS_FILE("fw_checks.mem"), .POSITIONS_FILE("fw_positions.mem"),
                 .INFO_FILE("fw_info.mem")) dut (
        .clk(clk), .rst(rst), .fetch_valid(fetch_valid), .fetch_fault(fetch_fault),
        .word_valid(word_valid), .word_fault(word_fault), .word_checks(word_checks),
        .word_positions(word_positions), .word_info(word_info));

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

    function automatic int checks_of(input int f);    return (3 * f + 1) % (1 << CB); endfunction
    function automatic int positions_of(input int f); return (5 * f + 2) % (1 << PB); endfunction
    function automatic int info_of(input int f);      return (7 * f + 3) % (1 << IB); endfunction

    // check the presented words now (scalars only)
    task automatic expect_f(input int f, input string tag);
        int g_v, g_f, g_c, g_p, g_i;
        g_v = word_valid; g_f = word_fault; g_c = word_checks; g_p = word_positions; g_i = word_info;
        if (f < 0) begin
            if (g_v !== 0) mismatch(tag, "word_valid", g_v, 0);
            if (g_f !== 0 || g_c !== 0 || g_p !== 0 || g_i !== 0) mismatch(tag, "words zero", g_c, 0);
        end else begin
            if (g_v !== 1) mismatch(tag, "word_valid", g_v, 1);
            if (g_f !== f) mismatch(tag, "word_fault", g_f, f);
            if (g_c !== checks_of(f)) mismatch(tag, "word_checks", g_c, checks_of(f));
            if (g_p !== positions_of(f)) mismatch(tag, "word_positions", g_p, positions_of(f));
            if (g_i !== info_of(f)) mismatch(tag, "word_info", g_i, info_of(f));
        end
    endtask

    // drive one cycle (request or idle) and check the words after its edge; the
    // bus is then driven idle with a garbage fault id, so word_fault must come
    // from the remembered request
    task automatic step(input logic req, input int f, input int exp_f, input string tag);
        fetch_valid = req; fetch_fault = FID_W'(f);
        @(posedge clk); #1;
        fetch_valid = 0; fetch_fault = '1;
        #1;
        expect_f(exp_f, tag);
    endtask

    int held, pending;

    initial begin
        rnd_state = 32'h2026_1019;
        fetch_valid = 0; fetch_fault = '0; rst = 0;
        rst = 1; repeat (2) @(posedge clk); #1; rst = 0;

        // ---- directed ----
        step(0, 0, -1, "step0 after reset");
        step(1, 4, 4, "step1 live");
        for (int k = 0; k < 5; k++) step(0, 0, 4, $sformatf("held k=%0d", k));
        step(1, 11, 11, "step7 replaced");
        step(0, 0, 11, "step8 held");
        for (int f = 0; f < 6; f++) step(1, f, f, $sformatf("b2b f=%0d", f));
        step(0, 0, 5, "step15 last of burst");

        // ---- random against a model ----
        held = 5;
        for (int t = 0; t < 400; t++) begin
            logic req;
            int f;
            req = (rnd() % 3) != 0;
            f = rnd() % NF;
            if (req) held = f;                 // visible right after this edge
            step(req, f, held, $sformatf("random t=%0d", t));
        end

        // ---- reset, then a request ----
        fetch_valid = 0;
        rst = 1; @(posedge clk); #1; rst = 0;
        fetch_fault = '1; #1;
        expect_f(-1, "after second reset");
        step(1, 17, 17, "request after reset");
        step(0, 0, 17, "held after reset");

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_FaultWords: PASS");
        else $display("tb_FaultWords: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
