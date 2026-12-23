// tb_RegFileRAM.sv - self-checking testbench for RegFileRAM (mirror of
// emulator/tests/lib/test_regfile_ram.cpp).
//
// DEPTH=16, WIDTH=8, init word i = (i*17+3) mod 256 from regfile_ram_init.mem.
// Two instances: READ_PORTS=2 and READ_PORTS=1 (port B tied off).  Both ports
// are checked before and after every edge: the old word during the write
// cycle, the new one after it.  Directed steps, then 500 random cycles against
// a software copy.
`timescale 1ns / 1ps

module tb_RegFileRAM;

    localparam int DEPTH  = 16;
    localparam int WIDTH  = 8;
    localparam int ADDR_W = 4;

    logic clk;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic              wr_en;
    logic [ADDR_W-1:0] wr_addr, rd_addr_b;
    logic [WIDTH-1:0]  wr_data, rd_a, rd_b;

    logic              wr_en1;
    logic [ADDR_W-1:0] wr_addr1;
    logic [WIDTH-1:0]  wr_data1, rd_a1, rd_b1;

    RegFileRAM #(.DEPTH(DEPTH), .WIDTH(WIDTH), .READ_PORTS(2),
                 .INIT_FILE("regfile_ram_init.mem")) dut2 (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_data_a(rd_a), .rd_addr_b(rd_addr_b), .rd_data_b(rd_b));

    RegFileRAM #(.DEPTH(DEPTH), .WIDTH(WIDTH), .READ_PORTS(1)) dut1 (
        .clk(clk), .wr_en(wr_en1), .wr_addr(wr_addr1), .wr_data(wr_data1),
        .rd_data_a(rd_a1), .rd_addr_b('0), .rd_data_b(rd_b1));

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

    // Drive one cycle on dut2 and check both ports before and after the edge.
    task automatic step(input logic              we,
                        input logic [ADDR_W-1:0] wa,
                        input logic [WIDTH-1:0]  wd,
                        input logic [ADDR_W-1:0] rb,
                        input logic [WIDTH-1:0]  exp_a_before,
                        input logic [WIDTH-1:0]  exp_b_before,
                        input logic [WIDTH-1:0]  exp_a_after,
                        input logic [WIDTH-1:0]  exp_b_after,
                        input string             tag);
        wr_en = we; wr_addr = wa; wr_data = wd; rd_addr_b = rb;
        #1;
        if (rd_a !== exp_a_before) fail($sformatf("%s: A before edge got %0d exp %0d", tag, rd_a, exp_a_before));
        if (rd_b !== exp_b_before) fail($sformatf("%s: B before edge got %0d exp %0d", tag, rd_b, exp_b_before));
        @(posedge clk); #1;
        if (rd_a !== exp_a_after) fail($sformatf("%s: A after edge got %0d exp %0d", tag, rd_a, exp_a_after));
        if (rd_b !== exp_b_after) fail($sformatf("%s: B after edge got %0d exp %0d", tag, rd_b, exp_b_after));
        wr_en = 1'b0;
    endtask

    logic [WIDTH-1:0] model [DEPTH];

    initial begin
        rnd_state = 32'h2026_1015;
        wr_en = 1'b0; wr_addr = '0; wr_data = '0; rd_addr_b = '0;
        wr_en1 = 1'b0; wr_addr1 = '0; wr_data1 = '0;
        for (int i = 0; i < DEPTH; i++) model[i] = WIDTH'((i * 17 + 3) % 256);
        @(posedge clk); #1;

        // ---- directed table ----
        step(1'b0, 4'd5, 8'h00, 4'd5, 8'd88,  8'd88,  8'd88,  8'd88,  "step0 init");
        step(1'b1, 4'd5, 8'hA5, 4'd5, 8'd88,  8'd88,  8'hA5,  8'hA5,  "step1 old-before-edge");
        step(1'b1, 4'd5, 8'h3C, 4'd6, 8'hA5,  8'd105, 8'h3C,  8'd105, "step2 B elsewhere");
        step(1'b0, 4'd5, 8'hFF, 4'd5, 8'h3C,  8'h3C,  8'h3C,  8'h3C,  "step3 wr_en low");
        model[5] = 8'h3C;

        // ---- random traffic against the software copy ----
        for (int t = 0; t < 500; t++) begin
            logic              we;
            logic [ADDR_W-1:0] wa, rb;
            logic [WIDTH-1:0]  wd, a_after;
            wa = ADDR_W'(rnd() % DEPTH); rb = ADDR_W'(rnd() % DEPTH);
            wd = WIDTH'(rnd() % 256);   we = (rnd() % 3) != 0;
            a_after = we ? wd : model[wa];
            step(we, wa, wd, rb, model[wa], model[rb], a_after, (we && rb == wa) ? wd : model[rb],
                 $sformatf("random %0d", t));
            if (we) model[wa] = wd;
        end

        // ---- one-port instance ----
        wr_en1 = 1'b1; wr_addr1 = 4'd9; wr_data1 = 8'h5A;
        @(posedge clk); #1; wr_en1 = 1'b0;
        if (rd_a1 !== 8'h5A) fail("1-port: port A read-back");
        wr_addr1 = 4'd10; #1;
        if (rd_a1 !== 8'h00) fail("1-port: other word untouched");
        if (rd_b1 !== 8'h00) fail("1-port: port B tied off");

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_RegFileRAM: PASS");
        else $display("tb_RegFileRAM: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
