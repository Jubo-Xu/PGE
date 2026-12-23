// LowestSetBitChunked.sv - isolate the lowest set bit, with a short carry chain.
//
// Bit-identical to `vec & (~vec + 1)`, with the carry split: every CHUNK-bit
// chunk isolates its own lowest bit concurrently, the lowest non-empty chunk is
// picked the same way and its answer is emitted (zeros elsewhere), so the path
// is CHUNK + NCH bits instead of WIDTH.  vec == 0 gives low == 0.  WIDTH need
// not be a multiple of CHUNK (zero-extended; the padding never wins).
`timescale 1ns / 1ps

module LowestSetBitChunked #(
    parameter int WIDTH = 640,
    parameter int CHUNK = 32,
    parameter int NCH   = (WIDTH + CHUNK - 1) / CHUNK,
    parameter int PW    = NCH * CHUNK
) (
    input  logic [WIDTH-1:0] vec,
    output logic [WIDTH-1:0] low        // one-hot, or zero when vec == 0
);

    logic [PW-1:0]  vec_p, low_p;
    logic [NCH-1:0] nonzero, sel;

    assign vec_p = PW'(vec);            // zero-extend; a no-op when PW == WIDTH

    genvar c;
    generate
        for (c = 0; c < NCH; c++) begin : g_chunk
            logic [CHUNK-1:0] ch, ch_low;

            assign ch     = vec_p[c*CHUNK +: CHUNK];
            assign ch_low = ch & (~ch + 1);        // CHUNK-bit ripple, concurrent
            assign nonzero[c] = |ch;

            // Emit this chunk's answer only if it is the lowest non-empty one.
            assign low_p[c*CHUNK +: CHUNK] = sel[c] ? ch_low : '0;
        end
    endgenerate

    assign sel = nonzero & (~nonzero + 1);         // lowest non-empty chunk

    assign low = low_p[WIDTH-1:0];

endmodule
