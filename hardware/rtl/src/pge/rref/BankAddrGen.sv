// BankAddrGen.sv - turn a pi-space detector bitmask into per-bank addresses.
// SystemC twin: emulator/include/pge/rref/bank_addr_gen.hpp.
//
// Combinational.  The compiler relabels detectors as pi = offset * BANKS +
// bank, so bank b's bits are mask[j * BANKS + b]: a fixed regrouping, pure
// wiring.  Per bank one decrementer gives the lowest set bit (one-hot), its
// offset (addr), en = |col and next_mask with that bit cleared.  Stage 1 feeds
// one fault's checks (at most one per bank: one evaluation, next_mask = 0);
// stage 3 feeds det_mask_final and iterates on next_mask, <= BANKS columns per
// cycle.  An empty mask gives zero everywhere, so an invalid transaction must
// present zeroed inputs (the caller's contract, not this module's).
//
// Parameters:
//   BANKS  number of banks (power of two)
//   DEPTH  words per bank
//   WIDTH  = BANKS*DEPTH, the pi index space
`timescale 1ns / 1ps

module BankAddrGen #(
    parameter int BANKS  = 16,
    parameter int DEPTH  = 40,
    parameter int WIDTH  = BANKS * DEPTH,
    parameter int ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
    input  logic [WIDTH-1:0]             mask,

    output logic [BANKS-1:0]             en,        // bank b has a set bit
    output logic [BANKS-1:0][ADDR_W-1:0] addr,      // its lowest set offset
    output logic [WIDTH-1:0]             next_mask  // mask, emitted bits cleared
);

    genvar b, j;
    generate
        for (b = 0; b < BANKS; b++) begin : g_bank

            logic [DEPTH-1:0] col, dec, lowbit, next_col;

            // de-interleave and re-interleave: pure wiring
            for (j = 0; j < DEPTH; j++) begin : g_wire
                assign col[j]                   = mask[j * BANKS + b];
                assign next_mask[j * BANKS + b] = next_col[j];
            end

            assign dec      = col - 1'b1;   // wraps to all-ones when col == 0
            assign lowbit   = col & ~dec;
            assign next_col = col &  dec;
            assign en[b]    = |col;

            // One-hot encode: at most one lowbit is set, so the single firing
            // assignment carries the offset.
            always_comb begin
                addr[b] = '0;
                for (int k = 0; k < DEPTH; k++)
                    if (lowbit[k]) addr[b] = ADDR_W'(k);
            end

        end
    endgenerate

endmodule
