// RegFileRAM.sv - read/write regfile with asynchronous reads (distributed RAM).
// SystemC twin: emulator/include/lib/regfile_ram.hpp.
//
// Port A writes at wr_addr and reads back the word at wr_addr asynchronously
// (the read-modify-write path of the grow block's tables); port B (READ_PORTS
// == 2) is an independent asynchronous read.  Every read returns the word as
// it stands before the edge.  No reset (distributed RAM): owners rewrite their
// tables per shot.  INIT_FILE preloads the contents from the compiler's .mem
// file ($readmemb / $readmemh), the same files the SystemC model parses.
//
// Parameters:
//   DEPTH, WIDTH  words, bits per word
//   READ_PORTS    1 = port A only (port B tied off), 2 = port A + port B
//   INIT_FILE, INIT_HEX, RAM_STYLE  as RegFileROM
`timescale 1ns / 1ps

module RegFileRAM #(
    parameter int DEPTH      = 16,
    parameter int WIDTH      = 8,
    parameter int READ_PORTS = 2,
    parameter int ADDR_W     = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter     INIT_FILE  = "",
    parameter bit INIT_HEX   = 1'b0,
    parameter     RAM_STYLE  = "distributed"
) (
    input  logic              clk,

    // port A: write side, with asynchronous read-back at wr_addr
    input  logic              wr_en,
    input  logic [ADDR_W-1:0] wr_addr,
    input  logic [WIDTH-1:0]  wr_data,
    output logic [WIDTH-1:0]  rd_data_a,

    // port B: independent asynchronous read (READ_PORTS == 2)
    input  logic [ADDR_W-1:0] rd_addr_b,
    output logic [WIDTH-1:0]  rd_data_b
);

    // synthesis translate_off
    initial begin
        if (READ_PORTS != 1 && READ_PORTS != 2)
            $error("RegFileRAM: READ_PORTS must be 1 or 2");
    end
    // synthesis translate_on

    (* ram_style = RAM_STYLE *)
    logic [WIDTH-1:0] mem [0:DEPTH-1];

    initial begin
        for (int i = 0; i < DEPTH; i++) mem[i] = '0;
        if (INIT_FILE != "") begin
            if (INIT_HEX) $readmemh(INIT_FILE, mem);
            else          $readmemb(INIT_FILE, mem);
        end
    end

    always_ff @(posedge clk)
        if (wr_en) mem[wr_addr] <= wr_data;

    assign rd_data_a = mem[wr_addr];                               // async read-back

    generate
        if (READ_PORTS == 2) begin : g_port_b
            assign rd_data_b = mem[rd_addr_b];                     // async read
        end else begin : g_no_port_b
            assign rd_data_b = '0;
        end
    endgenerate

endmodule
