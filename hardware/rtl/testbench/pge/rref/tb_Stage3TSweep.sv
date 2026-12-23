// tb_Stage3TSweep.sv - directed + randomised testbench for Stage3TSweep (mirror
// of emulator/tests/pge/rref/test_stage3_t_sweep.cpp).
//
// Stage 3 with a real BankedRAM whose ports the testbench owns while stage 3 is
// idle (preload and read-back go through the real ports).  Reference: swept()
// applies the M pivot / mask pairs in order to one column.  BANKS=4 DEPTH=4 M=4.
// Cases: no pivots (fast path, update_finish in the in_valid cycle), one pivot,
// no match, ordered chain, columns outside det_mask untouched, multi-group
// (cycle count = max popcount per bank), 100 random transactions.
// Self-checking, PASS/FAIL for Verilator / XSim.
`timescale 1ns / 1ps

module tb_Stage3TSweep;

    localparam int BANKS  = 4;
    localparam int DEPTH  = 4;
    localparam int WIDTH  = BANKS * DEPTH;      // 16
    localparam int M      = 4;
    localparam int ADDR_W = $clog2(DEPTH);      // 2

    logic clk;
    logic rst;
    initial begin clk = 1'b0; forever #5 clk = ~clk; end

    int errors = 0;

    // local xorshift PRNG (XSim rejects seeded $urandom; same stimulus in Verilator and XSim)
    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    // ------------------------------------------------------------------
    // DUT inputs
    // ------------------------------------------------------------------
    logic                    in_valid;
    logic [WIDTH-1:0]        in_det_mask_final;
    logic                    pre_valid;
    logic [WIDTH-1:0]        pre_det_mask;
    logic [M-1:0][WIDTH-1:0] in_pivot_bit, in_pivot_mask;
    logic                    in_any_pivot;
    assign in_any_pivot = (in_pivot_bit != '0);
    logic                    update_finish;

    // ------------------------------------------------------------------
    // memory port ownership mux
    // ------------------------------------------------------------------
    logic test_owns_memory;

    logic [BANKS-1:0]             s3_rd_en, s3_wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] s3_rd_addr, s3_wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  s3_wr_data;

    logic [BANKS-1:0]             tb_rd_en, tb_wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] tb_rd_addr, tb_wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  tb_wr_data;

    logic [BANKS-1:0]             ram_rd_en, ram_wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] ram_rd_addr, ram_wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  ram_wr_data, ram_rd_data;

    assign ram_rd_en   = test_owns_memory ? tb_rd_en   : s3_rd_en;
    assign ram_rd_addr = test_owns_memory ? tb_rd_addr : s3_rd_addr;
    assign ram_wr_en   = test_owns_memory ? tb_wr_en   : s3_wr_en;
    assign ram_wr_addr = test_owns_memory ? tb_wr_addr : s3_wr_addr;
    assign ram_wr_data = test_owns_memory ? tb_wr_data : s3_wr_data;

    Stage3TSweep #(.BANKS(BANKS), .DEPTH(DEPTH), .M(M)) dut (
        .clk, .rst,
        .pre_valid, .pre_det_mask,
        .in_valid, .in_any_pivot, .in_pivot_bit, .in_pivot_mask, .in_det_mask_final,
        .update_finish,
        .rd_en(s3_rd_en), .rd_addr(s3_rd_addr), .rd_data(ram_rd_data),
        .wr_en(s3_wr_en), .wr_addr(s3_wr_addr), .wr_data(s3_wr_data));

    BankedRAM #(.BANKS(BANKS), .DEPTH(DEPTH), .WIDTH(WIDTH),
                .RAM_STYLE("distributed")) ram (
        .clk,
        .rd_en(ram_rd_en), .rd_addr(ram_rd_addr), .rd_data(ram_rd_data),
        .wr_en(ram_wr_en), .wr_addr(ram_wr_addr), .wr_data(ram_wr_data));

    // ------------------------------------------------------------------
    // reference model
    // ------------------------------------------------------------------
    // test vectors at module scope (XSim dislikes packed-array locals in tasks)
    logic [WIDTH-1:0]        tv_det;
    logic [M-1:0][WIDTH-1:0] tv_pivot, tv_mask;

    logic [WIDTH-1:0] model_before [0:WIDTH-1];   // preloaded column values

    function automatic int bank_of(input int index);
        return index % BANKS;
    endfunction

    function automatic int offset_of(input int index);
        return index / BANKS;
    endfunction

    function automatic logic [WIDTH-1:0] bit_at(input int position);
        logic [WIDTH-1:0] v;
        v = '0;
        v[position] = 1'b1;
        return v;
    endfunction

    // the pivot chain applied to one column, in order
    function automatic logic [WIDTH-1:0] swept(input logic [WIDTH-1:0] column);
        logic [WIDTH-1:0] v;
        v = column;
        for (int j = 0; j < M; j++)
            if ((v & tv_pivot[j]) != '0) v = v ^ tv_mask[j];
        return v;
    endfunction

    // ------------------------------------------------------------------
    // driving
    // ------------------------------------------------------------------
    task automatic fail(input string what);
        errors++;
        if (errors < 30) $display("  MISMATCH %s", what);
    endtask

    task automatic step();
        @(posedge clk);
        #1;
    endtask

    task automatic drive_idle();
        in_valid          = 1'b0;
        in_det_mask_final = '0;
        pre_valid         = 1'b0;
        pre_det_mask      = '0;
        in_pivot_bit      = '0;
        in_pivot_mask     = '0;
        tb_rd_en = '0; tb_rd_addr = '0;
        tb_wr_en = '0; tb_wr_addr = '0; tb_wr_data = '0;
    endtask

    task automatic apply_reset();
        test_owns_memory = 1'b1;
        drive_idle();
        rst = 1'b1; step();
        rst = 1'b0; drive_idle();
        tv_det = '0; tv_pivot = '0; tv_mask = '0;
    endtask

    // write one column through the real write port
    task automatic poke_column(input int index, input logic [WIDTH-1:0] value);
        drive_idle();
        tb_wr_en[bank_of(index)]   = 1'b1;
        tb_wr_addr[bank_of(index)] = ADDR_W'(offset_of(index));
        tb_wr_data[bank_of(index)] = value;
        step();                       // this edge commits the write
        drive_idle();
        model_before[index] = value;
    endtask

    // read one column back through the real read port
    logic [WIDTH-1:0] peeked;
    task automatic peek_column(input int index);
        drive_idle();
        tb_rd_en[bank_of(index)]   = 1'b1;
        tb_rd_addr[bank_of(index)] = ADDR_W'(offset_of(index));
        step();                       // this edge samples rd_en; data valid after
        drive_idle();
        peeked = ram_rd_data[bank_of(index)];
    endtask

    task automatic expect_column(input int index,
                                 input logic [WIDTH-1:0] expected,
                                 input string tag);
        peek_column(index);
        if (peeked !== expected)
            fail($sformatf("%s: column %0d got=%04h exp=%04h",
                           tag, index, peeked, expected));
    endtask

    // one transaction from tv_*; run_cycles = in_valid to update_finish inclusive
    int run_cycles;
    task automatic run_transaction();
        test_owns_memory = 1'b0;
        drive_idle();
        // the mask one cycle ahead, as stage 1 hands it to stage 2
        pre_valid    = 1'b1;
        pre_det_mask = tv_det;
        step();
        drive_idle();
        in_valid          = 1'b1;
        in_det_mask_final = tv_det;
        in_pivot_bit      = tv_pivot;
        in_pivot_mask     = tv_mask;
        // update_finish is combinational and may be high in the in_valid cycle
        // itself (no pivots, one group): sample before every edge
        #1;
        run_cycles = 1;
        while (!update_finish) begin
            step();                   // edge: this group's write commits; +1
            drive_idle();             // in_valid low from the second cycle on
            #1;                       // let the combinational outputs settle
            run_cycles++;
            if (run_cycles > 500) begin
                fail("sweep never finished");
                break;
            end
        end

        // the last write data is presented now; this edge commits it
        step();
        drive_idle();
        #1;
        if (update_finish) fail("update_finish must be a one-cycle pulse");

        test_owns_memory = 1'b1;
        drive_idle();
        step();
    endtask

    // ------------------------------------------------------------------
    // cases
    // ------------------------------------------------------------------
    int    popcount_per_bank [0:BANKS-1];
    int    expected_cycles;
    string trial_tag;

    initial begin
        rnd_state = 32'h2026_0818;

        // ---- 1. no pivots: fast path, memory untouched ----
        apply_reset();
        poke_column(5, bit_at(5) | bit_at(9));
        tv_det = bit_at(5) | bit_at(9);
        run_transaction();
        if (run_cycles != 1)
            fail($sformatf("no pivots: update_finish must be 1 cycle after in_valid (got %0d)",
                           run_cycles));
        expect_column(5, bit_at(5) | bit_at(9), "no pivots");

        // ---- 2. one pivot, one matching column ----
        apply_reset();
        tv_pivot[0] = bit_at(6);
        tv_mask[0]  = bit_at(7);
        poke_column(2, bit_at(6));               // matches the pivot
        tv_det = bit_at(2);
        run_transaction();
        expect_column(2, bit_at(6) | bit_at(7), "one pivot");

        // ---- 3. a column matching no pivot is left alone ----
        apply_reset();
        tv_pivot[0] = bit_at(6);
        tv_mask[0]  = bit_at(7);
        poke_column(3, bit_at(1) | bit_at(4));   // no bit at 6
        tv_det = bit_at(3);
        run_transaction();
        expect_column(3, bit_at(1) | bit_at(4), "no match");

        // ---- 4. several pivots applied in order ----
        apply_reset();
        tv_pivot[0] = bit_at(1);
        tv_mask[0]  = bit_at(8);                 // sets bit 8 ...
        tv_pivot[1] = bit_at(8);                 // ... which pivot 1 then matches
        tv_mask[1]  = bit_at(12);
        poke_column(0, bit_at(1));
        tv_det = bit_at(0);
        run_transaction();
        // {1} -> ^{8} -> {1,8} -> matches pivot 1 -> ^{12} -> {1,8,12}
        expect_column(0, bit_at(1) | bit_at(8) | bit_at(12), "ordered chain");
        expect_column(0, swept(bit_at(1)), "ordered chain vs reference");

        // ---- 5. columns outside det_mask_final are untouched ----
        apply_reset();
        tv_pivot[0] = bit_at(6);
        tv_mask[0]  = bit_at(7);
        poke_column(2,  bit_at(6));              // inside the mask
        poke_column(11, bit_at(6));              // outside it
        tv_det = bit_at(2);
        run_transaction();
        expect_column(2,  bit_at(6) | bit_at(7), "outside: in-mask swept");
        expect_column(11, bit_at(6),             "outside: out-of-mask NOT swept");

        // ---- 6. cycle count is max-popcount-per-bank ----
        apply_reset();
        tv_pivot[0] = bit_at(0);
        tv_mask[0]  = bit_at(15);
        // bank 1 holds columns 1, 5 and 9: three groups
        poke_column(1, bit_at(0));
        poke_column(5, bit_at(0));
        poke_column(9, bit_at(0));
        poke_column(2, bit_at(0));
        tv_det = bit_at(1) | bit_at(5) | bit_at(9) | bit_at(2);
        run_transaction();
        if (run_cycles != 3)
            fail($sformatf("multi-group: cycle count got=%0d exp=3", run_cycles));
        expect_column(1, bit_at(0) | bit_at(15), "multi-group");
        expect_column(5, bit_at(0) | bit_at(15), "multi-group");
        expect_column(9, bit_at(0) | bit_at(15), "multi-group");
        expect_column(2, bit_at(0) | bit_at(15), "multi-group");

        // ---- 7. randomised ----
        for (int trial = 0; trial < 100; trial++) begin
            apply_reset();

            // preload every column with a random value
            for (int k = 0; k < WIDTH; k++) begin
                logic [WIDTH-1:0] value;
                value = '0;
                for (int i = 0; i < WIDTH; i++)
                    if ((rnd() % 100) < 30) value[i] = 1'b1;
                poke_column(k, value);
            end

            for (int k = 0; k < WIDTH; k++) tv_det[k] = rnd() % 2;

            tv_pivot = '0;
            tv_mask  = '0;
            for (int j = 0; j < M; j++) begin
                if (rnd() % 4 == 0) continue;      // some steps have no pivot
                tv_pivot[j][rnd() % WIDTH] = 1'b1;
                for (int i = 0; i < WIDTH; i++)
                    if ((rnd() % 100) < 20) tv_mask[j][i] = 1'b1;
            end

            // expected duration: the busiest bank in det_mask, or 1 without pivots
            for (int b = 0; b < BANKS; b++) popcount_per_bank[b] = 0;
            for (int k = 0; k < WIDTH; k++)
                if (tv_det[k]) popcount_per_bank[bank_of(k)]++;
            expected_cycles = 0;
            for (int b = 0; b < BANKS; b++)
                if (popcount_per_bank[b] > expected_cycles)
                    expected_cycles = popcount_per_bank[b];
            if (tv_pivot == '0) expected_cycles = 1;
            if (expected_cycles == 0) expected_cycles = 1;

            run_transaction();

            trial_tag = $sformatf("random trial %0d", trial);
            if (run_cycles != expected_cycles)
                fail($sformatf("%s: cycles got=%0d exp=%0d",
                               trial_tag, run_cycles, expected_cycles));

            for (int k = 0; k < WIDTH; k++)
                expect_column(k, tv_det[k] ? swept(model_before[k])
                                           : model_before[k], trial_tag);
        end

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_Stage3TSweep: PASS");
        else $display("tb_Stage3TSweep: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
