// tb_SyncROM.sv - directed testbench for SyncROM (mirror of
// emulator/tests/lib/test_sync_rom.cpp).
//
// sync_rom_init.mem: mem[i] = 3*i + 1 (DEPTH=8).  Each step drives (en, addr)
// on a negedge and checks the registered outputs after the following posedge
// (1-cycle read latency): back-to-back reads without a bubble, and data zeroed
// (not held) while en is low, as in the SystemC model.
`timescale 1ns / 1ps

module tb_SyncROM;

    localparam int DEPTH  = 8;
    localparam int WIDTH  = 8;
    localparam int ADDR_W = 3;

    logic clk;
    initial begin                  // 100 MHz, one driving process
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    logic              en;
    logic [ADDR_W-1:0] addr;
    logic [WIDTH-1:0]  data;
    logic              data_valid;

    int errors = 0;

    SyncROM #(
        .DEPTH     (DEPTH),
        .WIDTH     (WIDTH),
        .INIT_FILE ("sync_rom_init.mem"),
        .INIT_HEX  (1'b0)
    ) dut (
        .clk        (clk),
        .en         (en),
        .addr       (addr),
        .data       (data),
        .data_valid (data_valid)
    );

    // drive (en, addr) for one cycle, then check the registered outputs
    task automatic step(input logic              e,
                        input logic [ADDR_W-1:0] a,
                        input logic              exp_valid,
                        input logic [WIDTH-1:0]  exp_data,
                        input string             tag);
        @(negedge clk);
        en   = e;
        addr = a;
        @(posedge clk);
        #1;
        if (data_valid !== exp_valid || data !== exp_data) begin
            errors++;
            $display("  MISMATCH %-22s got valid=%0b data=%3d   exp valid=%0b data=%3d",
                     tag, data_valid, data, exp_valid, exp_data);
        end else begin
            $display("  ok       %-22s     valid=%0b data=%3d", tag, data_valid, data);
        end
    endtask

    initial begin
        en   = 1'b0;
        addr = '0;
        $display("tb_SyncROM: DEPTH=%0d WIDTH=%0d", DEPTH, WIDTH);

        step(1'b0, 3'd0, 1'b0, 8'd0,  "idle");
        step(1'b1, 3'd2, 1'b1, 8'd7,  "read mem[2]");
        step(1'b1, 3'd3, 1'b1, 8'd10, "back-to-back mem[3]");
        step(1'b1, 3'd4, 1'b1, 8'd13, "back-to-back mem[4]");
        step(1'b0, 3'd0, 1'b0, 8'd0,  "en low -> data 0");
        step(1'b1, 3'd7, 1'b1, 8'd22, "read mem[7]");
        step(1'b0, 3'd0, 1'b0, 8'd0,  "en low -> data 0");

        if (errors == 0) $display("tb_SyncROM: PASS");
        else             $display("tb_SyncROM: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
