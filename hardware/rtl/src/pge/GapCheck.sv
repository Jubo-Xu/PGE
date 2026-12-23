// GapCheck.sv - the shot decision of the PGE top: reject or not.
// SystemC twin: emulator/include/pge/gap_check.hpp.
//
// Combinational.  v1 = the binary gap: reject as soon as the global RREF
// reports n_logical != 0 (N_L never decreases within a shot, so the first
// non-zero value is final).  The top evaluates it in Grow's done cycle only.
`timescale 1ns / 1ps
module GapCheck #(
    parameter int NL_W = 32
) (
    input  logic [NL_W-1:0] n_logical,
    output logic            reject
);
    assign reject = (n_logical != '0);
endmodule
