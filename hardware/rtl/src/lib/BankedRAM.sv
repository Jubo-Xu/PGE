// BankedRAM.sv - banked read/write RAM (the RREF engine's M_T column store).
// SystemC twin: emulator/include/lib/banked_ram.hpp.
//
// BANKS x DEPTH words of WIDTH bits, one read and one write port per bank; the
// caller presents per-bank offsets (index = offset * BANKS + bank, power-of-two
// BANKS).  Reads are asynchronous (distributed RAM); a bank with rd_en low
// drives zero; a read during a write to the same address returns the old
// word.  No reset: a column is read only after the current shot has written it.
//
// Parameters:
//   BANKS, DEPTH, WIDTH   geometry
//   RAM_STYLE             Vivado ram_style: distributed (default) / block / auto
`timescale 1ns / 1ps

module BankedRAM #(
    parameter int BANKS     = 16,
    parameter int DEPTH     = 40,
    parameter int WIDTH     = 640,
    parameter int ADDR_W    = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter     RAM_STYLE = "distributed"
) (
    input  logic clk,

    input  logic [BANKS-1:0]             rd_en,
    input  logic [BANKS-1:0][ADDR_W-1:0] rd_addr,
    output logic [BANKS-1:0][WIDTH-1:0]  rd_data,    // asynchronous

    input  logic [BANKS-1:0]             wr_en,
    input  logic [BANKS-1:0][ADDR_W-1:0] wr_addr,
    input  logic [BANKS-1:0][WIDTH-1:0]  wr_data
);

    genvar b;
    generate
        for (b = 0; b < BANKS; b++) begin : g_bank

            (* ram_style = RAM_STYLE *)
            logic [WIDTH-1:0] mem [0:DEPTH-1];

            always_ff @(posedge clk)
                if (wr_en[b]) mem[wr_addr[b]] <= wr_data[b];

            assign rd_data[b] = rd_en[b] ? mem[rd_addr[b]] : {WIDTH{1'b0}};

        end
    endgenerate

endmodule
