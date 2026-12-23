// tb_BankAddrGen.sv - directed + randomised testbench for BankAddrGen (mirror
// of emulator/tests/pge/rref/test_bank_addr_gen.cpp).
//
// Combinational, no clock.  Two DUTs: a 4x4 (WIDTH=16) one for the directed
// table (index = offset*BANKS + bank; several bits in one bank -> the lowest
// offset is emitted, the rest deferred to next_mask) and the real 16x40
// geometry for the iteration property (every set bit emitted exactly once, in
// max-popcount-per-bank evaluations).  Self-checking, PASS/FAIL for Verilator / XSim.
`timescale 1ns / 1ps

module tb_BankAddrGen;

    // ---- small DUT: directed table ----
    localparam int SB = 4, SD = 4, SW = SB * SD, SA = 2;

    logic [SW-1:0]        s_mask;
    logic [SB-1:0]        s_en;
    logic [SB-1:0][SA-1:0] s_addr;
    logic [SW-1:0]        s_next;

    BankAddrGen #(.BANKS(SB), .DEPTH(SD)) dut_small (
        .mask(s_mask), .en(s_en), .addr(s_addr), .next_mask(s_next));

    // ---- big DUT: the real geometry, for the iteration property ----
    localparam int BB = 16, BD = 40, BW = BB * BD, BA = 6;

    logic [BW-1:0]         b_mask;
    logic [BB-1:0]         b_en;
    logic [BB-1:0][BA-1:0] b_addr;
    logic [BW-1:0]         b_next;

    BankAddrGen #(.BANKS(BB), .DEPTH(BD)) dut_big (
        .mask(b_mask), .en(b_en), .addr(b_addr), .next_mask(b_next));

    int errors = 0;

    // local xorshift PRNG (XSim rejects seeded $urandom; same stimulus in Verilator and XSim)
    logic [31:0] rnd_state;

    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    task automatic fail(input string what);
        errors++;
        $display("  MISMATCH %s", what);
    endtask

    // one directed step on the small DUT
    task automatic step(input int          num,
                        input logic [SW-1:0] m,
                        input logic [SB-1:0] exp_en,
                        input logic [SW-1:0] exp_next);
        s_mask = m;
        #1;
        if (s_en !== exp_en)
            fail($sformatf("step %0d: en got=%b exp=%b", num, s_en, exp_en));
        if (s_next !== exp_next)
            fail($sformatf("step %0d: next_mask got=%04h exp=%04h",
                           num, s_next, exp_next));
    endtask

    task automatic check_addr(input int num, input int bank, input int exp);
        if (s_addr[bank] !== SA'(exp))
            fail($sformatf("step %0d: addr[%0d] got=%0d exp=%0d",
                           num, bank, s_addr[bank], exp));
    endtask

    logic [BW-1:0] m, cur, seen, emitted;
    int steps, exp_steps, pop;

    initial begin
        b_mask = '0;

        // ---- steps 0-6: the directed table ----
        step(0, 16'h0000, 4'b0000, 16'h0000);
        step(1, 16'h0001, 4'b0001, 16'h0000); check_addr(1, 0, 0);
        step(2, 16'h0020, 4'b0010, 16'h0000); check_addr(2, 1, 1);
        step(3, 16'h8000, 4'b1000, 16'h0000); check_addr(3, 3, 3);
        step(4, 16'h4040, 4'b0100, 16'h4000); check_addr(4, 2, 1);
        step(5, 16'h8421, 4'b1111, 16'h0000);
        check_addr(5, 0, 0); check_addr(5, 1, 1);
        check_addr(5, 2, 2); check_addr(5, 3, 3);
        step(6, 16'h4444, 4'b0100, 16'h4440); check_addr(6, 2, 0);

        // ---- iteration: every set bit once, done in max-popcount-per-bank steps ----
        rnd_state = 32'h2026_0816;      // any non-zero seed
        for (int trial = 0; trial < 40; trial++) begin
            for (int i = 0; i < BW; i++) m[i] = ((rnd() % 100) < 40);

            exp_steps = 0;
            for (int bnk = 0; bnk < BB; bnk++) begin
                pop = 0;
                for (int j = 0; j < BD; j++) if (m[j*BB + bnk]) pop++;
                if (pop > exp_steps) exp_steps = pop;
            end

            cur = m; seen = '0; steps = 0;
            forever begin
                b_mask = cur;
                #1;
                if (b_en == '0) break;

                emitted = cur & ~b_next;

                // at most one bit per bank may be emitted per evaluation
                for (int bnk = 0; bnk < BB; bnk++) begin
                    pop = 0;
                    for (int j = 0; j < BD; j++) if (emitted[j*BB + bnk]) pop++;
                    if (pop > 1)
                        fail($sformatf("trial %0d: bank %0d emitted %0d bits",
                                       trial, bnk, pop));
                    // and it must be that bank's LOWEST set offset
                    if (pop == 1)
                        for (int j = 0; j < b_addr[bnk]; j++)
                            if (cur[j*BB + bnk])
                                fail($sformatf("trial %0d: bank %0d skipped offset %0d",
                                               trial, bnk, j));
                end

                if ((seen & emitted) != '0)
                    fail($sformatf("trial %0d: a bit was emitted twice", trial));
                seen    = seen | emitted;
                cur     = b_next;
                steps++;
                if (steps > BD + 1) begin
                    fail($sformatf("trial %0d: iteration did not terminate", trial));
                    break;
                end
            end

            if (steps !== exp_steps)
                fail($sformatf("trial %0d: steps got=%0d exp=%0d (max popcount)",
                               trial, steps, exp_steps));
            if (seen !== m)
                fail($sformatf("trial %0d: emitted set != mask", trial));
            if (cur !== '0)
                fail($sformatf("trial %0d: residual not empty", trial));
        end

        #10;
        if (errors == 0) $display("tb_BankAddrGen: PASS");
        else             $display("tb_BankAddrGen: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
