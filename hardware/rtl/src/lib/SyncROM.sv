// SyncROM.sv - synchronous-read ROM (block RAM).
// SystemC twin: emulator/include/lib/sync_rom.hpp.
//
// Assert en with addr; one cycle later data = mem[addr] and data_valid is high
// (back-to-back reads stream without a bubble; data is 0 when !data_valid).
// No reset: the output register models a BRAM's and data_valid follows en by
// one cycle.  The read stays pure (`if (en) mem_q <= mem[addr]`) so synthesis
// infers a BRAM with a read enable; the zeroing is a mux after it.  INIT_FILE
// ($readmemb / $readmemh, the compiler's .mem format) is baked into the BRAM
// INIT strings by Vivado synthesis.  Out-of-range addresses read X.
`timescale 1ns / 1ps

module SyncROM #(
    parameter int DEPTH     = 8,
    parameter int WIDTH     = 8,
    parameter int ADDR_W    = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter     INIT_FILE = "",       // "" = leave zero-initialised
    parameter bit INIT_HEX  = 1'b0,     // 0 = $readmemb, 1 = $readmemh
    parameter     RAM_STYLE = "block"   // Vivado ram_style: block / distributed / registers / auto
) (
    input  logic              clk,
    input  logic              en,          // read enable
    input  logic [ADDR_W-1:0] addr,        // read address (sampled when en)

    output logic [WIDTH-1:0]  data,        // mem[addr] one cycle after en (0 when !data_valid)
    output logic              data_valid   // en, delayed one cycle
);

    // storage
    (* ram_style = RAM_STYLE *)
    logic [WIDTH-1:0] mem [0:DEPTH-1];

    initial begin
        for (int i = 0; i < DEPTH; i++) mem[i] = '0;
        if (INIT_FILE != "") begin
            if (INIT_HEX) $readmemh(INIT_FILE, mem);
            else          $readmemb(INIT_FILE, mem);
        end
    end

    // BRAM read stage: holds when en is low
    logic [WIDTH-1:0] mem_q;
    logic             vld_q;

    always_ff @(posedge clk) begin
        if (en) mem_q <= mem[addr];
        vld_q <= en;
    end

    // output stage: data is zero when not valid
    assign data_valid = vld_q;
    assign data       = vld_q ? mem_q : '0;

endmodule
