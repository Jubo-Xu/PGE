// tb_LowestSetBitChunked.sv - equivalence testbench for LowestSetBitChunked.
//
// Reference = the flat form `vec & (~vec + 1)`; the chunked module must be
// bit-identical.  Combinational, no clock.  CHUNK 16 / 32 / 64 on the same
// W=640 vector (chunk boundaries in different places), plus WIDTH=100 with
// CHUNK=32 (zero-padded top chunk).  Cases: empty, every single bit, pairs
// straddling a chunk boundary, the answer in a late chunk, random sparse and
// dense vectors.
`timescale 1ns / 1ps

module tb_LowestSetBitChunked;

    localparam int W = 640;
    localparam int WP = 100;          // not a multiple of any CHUNK below

    logic [W-1:0]  vec;
    logic [W-1:0]  low16, low32, low64, ref_low;

    logic [WP-1:0] vec_p, low_p, ref_p;

    int errors = 0;

    // local xorshift PRNG (XSim rejects seeded $urandom; same stimulus in Verilator and XSim)
    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    LowestSetBitChunked #(.WIDTH(W), .CHUNK(16)) u16 (.vec(vec), .low(low16));
    LowestSetBitChunked #(.WIDTH(W), .CHUNK(32)) u32 (.vec(vec), .low(low32));
    LowestSetBitChunked #(.WIDTH(W), .CHUNK(64)) u64 (.vec(vec), .low(low64));

    LowestSetBitChunked #(.WIDTH(WP), .CHUNK(32)) up (.vec(vec_p), .low(low_p));

    // the flat form is the reference
    assign ref_low = vec   & (~vec   + 1);
    assign ref_p   = vec_p & (~vec_p + 1);

    task automatic fail(input string what);
        errors++;
        if (errors < 20) $display("  MISMATCH %s", what);
    endtask

    // compare all three chunkings of the wide vector
    task automatic check_w(input string tag);
        #1;
        if (low16 !== ref_low) fail($sformatf("%s: CHUNK=16", tag));
        if (low32 !== ref_low) fail($sformatf("%s: CHUNK=32", tag));
        if (low64 !== ref_low) fail($sformatf("%s: CHUNK=64", tag));
    endtask

    task automatic check_p(input string tag);
        #1;
        if (low_p !== ref_p) fail($sformatf("%s: WIDTH=%0d CHUNK=32", tag, WP));
    endtask

    initial begin
        rnd_state = 32'h2026_0817;
        vec = '0; vec_p = '0;

        // ---- 1. empty vector ----
        check_w("empty");
        check_p("empty");

        // ---- 2. a single bit at every position ----
        for (int i = 0; i < W; i++) begin
            vec = '0; vec[i] = 1'b1;
            check_w($sformatf("single bit %0d", i));
        end

        // ---- 3. pairs straddling a chunk boundary: the lower bit must win ----
        for (int ch = 16; ch <= 64; ch = ch * 2)
            for (int c = 1; c * ch < W; c++) begin
                vec = '0;
                vec[c*ch - 1] = 1'b1;      // last bit of the previous chunk
                vec[c*ch]     = 1'b1;      // first bit of this chunk
                check_w($sformatf("boundary %0d at chunk %0d", c*ch, ch));
            end

        // ---- 4. the answer in a late chunk, everything below empty ----
        for (int i = W - 8; i < W; i++) begin
            vec = '0; vec[i] = 1'b1;
            for (int r = 0; r < 3; r++) begin
                int hi;
                hi = i + 1 + (rnd() % (W - i - 1 > 0 ? W - i - 1 : 1));
                if (hi < W) vec[hi] = 1'b1;      // extra bits ABOVE the answer
            end
            check_w($sformatf("late chunk %0d", i));
        end

        // ---- 5. randomised multi-bit ----
        for (int t = 0; t < 500; t++) begin
            for (int i = 0; i < W; i++) vec[i] = (rnd() % 100) < 5;
            check_w($sformatf("random %0d", t));
        end
        for (int t = 0; t < 200; t++) begin
            for (int i = 0; i < W; i++) vec[i] = (rnd() % 100) < 60;
            check_w($sformatf("dense %0d", t));
        end

        // ---- 6. non-multiple WIDTH: the top chunk is partly padding ----
        for (int i = 0; i < WP; i++) begin
            vec_p = '0; vec_p[i] = 1'b1;
            check_p($sformatf("pad single bit %0d", i));
        end
        for (int t = 0; t < 200; t++) begin
            for (int i = 0; i < WP; i++) vec_p[i] = (rnd() % 100) < 20;
            check_p($sformatf("pad random %0d", t));
        end

        #10;
        if (errors == 0) $display("tb_LowestSetBitChunked: PASS");
        else $display("tb_LowestSetBitChunked: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
