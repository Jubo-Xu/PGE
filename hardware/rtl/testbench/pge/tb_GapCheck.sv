// tb_GapCheck.sv - unit test for GapCheck (mirror of test_gap_check.cpp).
//
// Cases: n_logical 0 -> reject 0; 1, 2, 7, 0xffff, 0xffffffff -> reject 1;
// back to 0 -> reject 0 (no stickiness).  Also NL_W = 16 on a second instance.
`timescale 1ns/1ps
module tb_GapCheck;
    logic [31:0] n32;
    logic [15:0] n16;
    logic        r32, r16;

    GapCheck #(.NL_W(32)) dut32 (.n_logical(n32), .reject(r32));
    GapCheck #(.NL_W(16)) dut16 (.n_logical(n16), .reject(r16));

    int fails = 0, checks = 0;
    task automatic chk(input logic ok, input string what);
        checks++;
        if (ok !== 1'b1) begin fails++; $display("  FAIL: %s", what); end
    endtask

    logic [31:0] seq [0:7] = '{0, 1, 0, 2, 7, 32'hffff, 32'hffffffff, 0};

    initial begin
        for (int i = 0; i < 8; i++) begin
            n32 = seq[i]; n16 = seq[i][15:0];
            #1;
            chk(r32 === (seq[i] != 0),       $sformatf("w32 n_logical %0d", seq[i]));
            chk(r16 === (seq[i][15:0] != 0), $sformatf("w16 n_logical %0d", seq[i][15:0]));
        end
        if (fails == 0) $display("tb_GapCheck: PASS (%0d checks)", checks);
        else            $display("tb_GapCheck: FAIL (%0d of %0d checks)", fails, checks);
        $finish;
    end
endmodule
