// ResetWalker.sv - the per-shot rewrite schedule for the walked tables.
// SystemC twin: emulator/include/pge/reset_walker.hpp.
//
// Distributed RAM has no bulk reset, so every shot rewrites the per-check
// tables word by word: offsets 0..DEPTH-1, every bank in the same cycle, the
// data supplied by the banks themselves.  The first write is in the start
// cycle; done is high with the last write, so the tables are readable the
// cycle after.  rst leaves the walker at offset 0 of a walk that then runs by
// itself; start while walking is a simulation error.
//
// Parameters:
//   DEPTH   words per bank; the walk is exactly DEPTH cycles
`timescale 1ns / 1ps

module ResetWalker #(
    parameter int DEPTH  = 40,
    parameter int ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
    input  logic              clk,
    input  logic              rst,         // asynchronous, active high

    input  logic              start,

    output logic              wr_valid,    // this cycle writes wr_offset in every bank
    output logic [ADDR_W-1:0] wr_offset,
    output logic              busy,        // start or walking
    output logic              done         // with the last write
);

    logic              walking;    // a walk is in progress (after its start cycle)
    logic [ADDR_W-1:0] next;       // offset the counter writes next

    // The offset written this cycle: 0 on a start, else the counter.
    logic              writing;
    logic [ADDR_W-1:0] offset;
    assign writing = start | walking;
    assign offset  = start ? '0 : next;

    assign wr_valid  = writing;
    assign wr_offset = writing ? offset : '0;
    assign busy      = writing;
    assign done      = writing & (offset == ADDR_W'(DEPTH - 1));

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            walking <= 1'b1;    // reset starts a walk from offset 0
            next    <= '0;
        end else if (start) begin
            // Offset 0 is written this cycle; the counter takes over from 1.
            walking <= (DEPTH > 1);
            next    <= ADDR_W'(1);
        end else if (walking) begin
            walking <= (int'(next) < DEPTH - 1);
            next    <= next + ADDR_W'(1);
        end
    end

    // synthesis translate_off
    always_ff @(posedge clk or posedge rst) begin
        if (!rst && start && walking)
            $error("ResetWalker: start while a walk is in progress");
    end
    // synthesis translate_on

endmodule
