// RegFileROM.sv - read-only regfile / ROM with asynchronous read.
// SystemC twin: emulator/include/lib/regfile_rom.hpp.
//
// data = mem[addr] combinationally (LUTRAM, no clock, no enable); SyncROM is
// the one-cycle block RAM sibling for anything deep.  INIT_FILE is read by
// $readmemb / $readmemh at elaboration (the compiler's .mem format: one word
// per line, MSB first) and Vivado synthesis bakes it into the LUTRAM INIT
// strings.  A non-power-of-two DEPTH reads X out of range; the SystemC model
// returns zero there.
`timescale 1ns / 1ps

module RegFileROM #(
    parameter int DEPTH     = 4,
    parameter int WIDTH     = 8,
    parameter int ADDR_W    = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter     INIT_FILE = "",             // "" = leave zero-initialised
    parameter bit INIT_HEX  = 1'b0,           // 0 = $readmemb, 1 = $readmemh
    parameter     RAM_STYLE = "distributed"   // Vivado ram_style: distributed / registers / block / auto
) (
    input  logic [ADDR_W-1:0] addr,
    output logic [WIDTH-1:0]  data
);

    // async read: distributed / registers / auto map cleanly; block RAM needs SyncROM
    (* ram_style = RAM_STYLE *)
    logic [WIDTH-1:0] mem [0:DEPTH-1];

    initial begin
        for (int i = 0; i < DEPTH; i++) mem[i] = '0;
        if (INIT_FILE != "") begin
            if (INIT_HEX) $readmemh(INIT_FILE, mem);
            else          $readmemb(INIT_FILE, mem);
        end
    end

    assign data = mem[addr];   // asynchronous read

endmodule
