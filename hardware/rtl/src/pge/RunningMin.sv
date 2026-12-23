// RunningMin.sv - the scan's sink: the best candidate of the sweep so far.
// SystemC twin: emulator/include/pge/running_min.hpp.
//
// Keeps the smallest (vw, fault) since the last marker.  When in_last
// arrives, winner_valid pulses for one cycle (the cycle after the marker)
// with the winner; winner_found says whether any candidate was seen;
// otherwise the winner outputs are zero.  fetch_valid / fetch_fault are
// raised combinationally in the cycle a candidate replaces the best, so the
// fault word read starts at once.  The best clears on the marker edge.
`timescale 1ns / 1ps

module RunningMin #(
    parameter int VW_W  = 16,
    parameter int FID_W = 12
) (
    input  logic             clk,
    input  logic             rst,            // asynchronous, active high

    input  logic             cand_valid,
    input  logic [VW_W-1:0]  cand_vw,
    input  logic [FID_W-1:0] cand_fault,
    input  logic             in_last,

    output logic             fetch_valid,    // combinational
    output logic [FID_W-1:0] fetch_fault,

    output logic             winner_valid,   // one cycle after the marker
    output logic             winner_found,
    output logic [VW_W-1:0]  winner_vw,
    output logic [FID_W-1:0] winner_fault
);

    logic             best_valid;
    logic [VW_W-1:0]  best_vw;
    logic [FID_W-1:0] best_fault;

    // does this cycle's candidate beat the best?
    logic replace;
    assign replace = cand_valid &&
                     (!best_valid ||
                      cand_vw < best_vw ||
                      (cand_vw == best_vw && cand_fault < best_fault));

    assign fetch_valid = replace;
    assign fetch_fault = replace ? cand_fault : '0;

    // the best as of the end of this cycle
    logic             found;
    logic [VW_W-1:0]  vw_now;
    logic [FID_W-1:0] fault_now;
    assign found     = replace | best_valid;
    assign vw_now    = replace ? cand_vw    : best_vw;
    assign fault_now = replace ? cand_fault : best_fault;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            best_valid   <= 1'b0;
            best_vw      <= '0;
            best_fault   <= '0;
            winner_valid <= 1'b0;
            winner_found <= 1'b0;
            winner_vw    <= '0;
            winner_fault <= '0;
        end else if (in_last) begin
            // the sweep is decided: report it, clear for the next one
            winner_valid <= 1'b1;
            winner_found <= found;
            winner_vw    <= found ? vw_now    : '0;
            winner_fault <= found ? fault_now : '0;
            best_valid   <= 1'b0;
            best_vw      <= '0;
            best_fault   <= '0;
        end else begin
            winner_valid <= 1'b0;
            winner_found <= 1'b0;
            winner_vw    <= '0;
            winner_fault <= '0;
            if (replace) begin
                best_valid <= 1'b1;
                best_vw    <= cand_vw;
                best_fault <= cand_fault;
            end
        end
    end

endmodule
