// tb_BankedRAM.sv - self-checking testbench for BankedRAM (mirror of
// emulator/tests/lib/test_banked_ram.cpp).
//
// BANKS=4, DEPTH=4, WIDTH=8.  The array is first filled with junk through
// hierarchical writes (an uninitialised LUTRAM), then: a read during a write
// returns the old word, the new word is visible right after the edge
// (asynchronous read), all banks read in one cycle, a disabled bank drives zero.
`timescale 1ns / 1ps

module tb_BankedRAM;

    localparam int BANKS = 4, DEPTH = 4, WIDTH = 8, ADDR_W = 2;

    logic clk;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic [BANKS-1:0]             rd_en,   wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] rd_addr, wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  rd_data, wr_data;
    int errors = 0;

    BankedRAM #(.BANKS(BANKS), .DEPTH(DEPTH), .WIDTH(WIDTH), .ADDR_W(ADDR_W)) dut (
        .clk(clk),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data));

    function automatic int bank_of(input int idx); bank_of = idx % BANKS; endfunction
    function automatic int off_of (input int idx); off_of  = idx / BANKS; endfunction
    function automatic logic [WIDTH-1:0] junk(input int idx); junk = 8'hC0 | WIDTH'(idx); endfunction

    // hierarchical access needs a constant generate index: one case per bank
    task automatic poke(input int bank, input int off, input logic [WIDTH-1:0] d);
        case (bank)
            0: dut.g_bank[0].mem[off] = d;
            1: dut.g_bank[1].mem[off] = d;
            2: dut.g_bank[2].mem[off] = d;
            default: dut.g_bank[3].mem[off] = d;
        endcase
    endtask

    task automatic idle();
        rd_en = '0; wr_en = '0;
        for (int i = 0; i < BANKS; i++) begin rd_addr[i] = '0; wr_addr[i] = '0; wr_data[i] = '0; end
    endtask
    task automatic align(); @(posedge clk); #1; endtask

    task automatic check(input logic [WIDTH-1:0] got, input logic [WIDTH-1:0] exp, input string what);
        if (got !== exp) begin errors++; $display("  MISMATCH %-44s got=%02h exp=%02h", what, got, exp); end
    endtask

    task automatic wr(input int idx, input logic [WIDTH-1:0] d);
        idle();
        wr_en[bank_of(idx)] = 1'b1; wr_addr[bank_of(idx)] = ADDR_W'(off_of(idx)); wr_data[bank_of(idx)] = d;
        align(); idle();
    endtask
    // present the address and read within the same cycle
    task automatic rd(input int idx, output logic [WIDTH-1:0] d);
        idle();
        rd_en[bank_of(idx)] = 1'b1; rd_addr[bank_of(idx)] = ADDR_W'(off_of(idx));
        #1; d = rd_data[bank_of(idx)];
        idle();
    endtask

    logic [WIDTH-1:0] d;

    initial begin
        idle();
        for (int i = 0; i < BANKS * DEPTH; i++) poke(bank_of(i), off_of(i), junk(i));
        align();

        $display("step 1: junk visible, no reset");
        rd(9, d); check(d, junk(9), "read after junk fill is the junk");

        $display("step 2: read-during-write returns the old word");
        idle();
        wr_en[bank_of(9)] = 1'b1; wr_addr[bank_of(9)] = ADDR_W'(off_of(9)); wr_data[bank_of(9)] = 8'hA5;
        rd_en[bank_of(9)] = 1'b1; rd_addr[bank_of(9)] = ADDR_W'(off_of(9));
        #1; check(rd_data[bank_of(9)], junk(9), "old word during the write cycle");

        $display("step 3: asynchronous read after the edge");
        align();
        check(rd_data[bank_of(9)], 8'hA5, "new word right after the edge, same address");
        idle();

        $display("step 4-5: all banks in one cycle");
        for (int i = 0; i < BANKS; i++) wr(3 * BANKS + i, 8'h10 + WIDTH'(i));
        idle();
        for (int i = 0; i < BANKS; i++) begin rd_en[i] = 1'b1; rd_addr[i] = ADDR_W'(3); end
        #1;
        for (int i = 0; i < BANKS; i++)
            check(rd_data[i], 8'h10 + WIDTH'(i), $sformatf("bank %0d read alongside all others", i));

        $display("step 6: disabled banks drive zero");
        rd_en = '0; #1;
        for (int i = 0; i < BANKS; i++)
            check(rd_data[i], 8'h00, $sformatf("bank %0d drives zero when disabled", i));
        idle(); align();

        $display("step 7: poked junk reads back");
        poke(bank_of(6), off_of(6), 8'h3C);
        rd(6, d); check(d, 8'h3C, "poked word reads back");
        align();
        rd(13, d); check(d, 8'h11, "earlier word still there");

        if (errors == 0) $display("tb_BankedRAM: PASS");
        else             $display("tb_BankedRAM: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
