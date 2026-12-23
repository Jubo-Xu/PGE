// tb_Stage2Classify.sv - directed + randomised testbench for Stage2Classify
// (mirror of emulator/tests/pge/rref/test_stage2_classify.cpp).
//
// A reference model (s', b, b_L, N_L) replays the classification chain; WIDTH=32
// M=4 NLOG=2.  Cases: b all ones after reset (first column independent), all
// independent, all dependent, row-op chain, N_L by the parity term, the L_new
// term and both (they cancel: XOR, not OR), s' hit and miss, cluster validity
// three ways, short transaction, 400 random transactions.
// Run with -GSTEPS_PER_CYCLE=4, 2 and 1.  Self-checking, PASS/FAIL for Verilator / XSim.
`timescale 1ns / 1ps

module tb_Stage2Classify #(
    parameter int STEPS_PER_CYCLE = 4      // run with -GSTEPS_PER_CYCLE=4, 2 and 1
);

    localparam int WIDTH = 32;
    localparam int M     = 4;
    localparam int NLOG  = 2;

    logic clk;
    logic rst;
    initial begin clk = 1'b0; forever #5 clk = ~clk; end

    logic                       in_valid;
    logic [M-1:0][WIDTH-1:0]    in_M_prime;
    logic [WIDTH-1:0]           in_det_mask_final, in_s_new;
    logic [M-1:0][NLOG-1:0]     in_L_new;

    logic                       out_valid;
    logic [M-1:0][WIDTH-1:0]    out_pivot_bit, out_pivot_mask;
    logic [WIDTH-1:0]           out_det_mask_final;
    logic [31:0]                out_n_logical;
    logic                       out_cluster_valid;

    int errors = 0;

    // local xorshift PRNG (XSim rejects seeded $urandom; same stimulus in Verilator and XSim)
    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    Stage2Classify #(.WIDTH(WIDTH), .M(M), .NLOG(NLOG),
                     .STEPS_PER_CYCLE(STEPS_PER_CYCLE)) dut (
        .clk, .rst, .in_valid, .in_M_prime, .in_det_mask_final, .in_s_new,
        .in_L_new,
        .out_valid, .out_pivot_bit, .out_pivot_mask, .out_det_mask_final,
        .out_n_logical, .out_cluster_valid, .out_verdict_valid(), .out_any_pivot());

    // ------------------------------------------------------------------
    // reference model
    // ------------------------------------------------------------------
    logic [WIDTH-1:0]           ref_s_prime, ref_b;
    logic [NLOG-1:0][WIDTH-1:0] ref_b_L;
    logic [31:0]                ref_n_logical;

    logic [M-1:0][WIDTH-1:0]    expected_pivot_bit, expected_pivot_mask;
    logic [31:0]                expected_n_logical;
    logic                       expected_cluster_valid;

    // scratch, at module scope: XSim dislikes array locals inside tasks
    logic [M-1:0][WIDTH-1:0] ref_column;
    logic [WIDTH-1:0]        ref_pivot, ref_mask;
    int                      ref_pivot_row;
    logic                    ref_flip;

    task automatic reset_reference();
        ref_s_prime   = '0;
        ref_b         = '1;          // every row starts pivot-free
        ref_b_L       = '0;
        ref_n_logical = '0;
    endtask

    task automatic run_reference();
        expected_pivot_bit  = '0;
        expected_pivot_mask = '0;

        for (int c = 0; c < M; c++) ref_column[c] = in_M_prime[c];
        ref_s_prime = ref_s_prime | in_s_new;

        for (int j = 0; j < M; j++) begin
            ref_pivot_row = -1;
            for (int i = 0; i < WIDTH; i++)
                if (in_det_mask_final[i] && ref_b[i] && ref_column[j][i]
                    && ref_pivot_row < 0)
                    ref_pivot_row = i;

            if (ref_pivot_row < 0) begin
                ref_flip = 1'b0;
                for (int l = 0; l < NLOG; l++)
                    if (^(ref_b_L[l] & ref_column[j]) ^ in_L_new[j][l])
                        ref_flip = 1'b1;
                if (ref_flip) ref_n_logical = ref_n_logical + 1;
            end else begin
                ref_pivot = '0;
                ref_pivot[ref_pivot_row] = 1'b1;
                ref_mask = ref_column[j];
                ref_mask[ref_pivot_row] = 1'b0;

                for (int k = j + 1; k < M; k++)
                    if (ref_column[k][ref_pivot_row])
                        ref_column[k] = ref_column[k] ^ ref_mask;

                if (ref_s_prime[ref_pivot_row])
                    ref_s_prime = ref_s_prime ^ ref_mask;

                for (int l = 0; l < NLOG; l++)
                    if (in_L_new[j][l]) ref_b_L[l][ref_pivot_row] = 1'b1;

                ref_b[ref_pivot_row]     = 1'b0;
                expected_pivot_bit[j]    = ref_pivot;
                expected_pivot_mask[j]   = ref_mask;
            end
        end
        expected_n_logical = ref_n_logical;

        // after the transaction, as the model's is_valid() after add_columns()
        expected_cluster_valid =
            ((ref_b & ref_s_prime & in_det_mask_final) == '0);
    endtask

    // ------------------------------------------------------------------
    // driving
    // ------------------------------------------------------------------
    task automatic fail(input string what);
        errors++;
        if (errors < 30) $display("  MISMATCH %s", what);
    endtask

    task automatic drive_idle();
        in_valid = 1'b0;
        in_M_prime = '0; in_det_mask_final = '0; in_s_new = '0; in_L_new = '0;
    endtask

    task automatic step();
        @(posedge clk);
        #1;
    endtask

    task automatic apply_reset();
        drive_idle();
        rst = 1'b1; step();
        rst = 1'b0; step();
        reset_reference();
    endtask

    // inputs already driven: compute the expectation from them, then clock them in
    task automatic run_transaction();
        run_reference();
        in_valid = 1'b1;
        step();
        drive_idle();                       // the inputs are gone after one cycle
        for (int c = 1; c < M / STEPS_PER_CYCLE; c++) begin
            if (out_valid) fail("out_valid before the last group of steps");
            step();
        end
        if (!out_valid) fail("out_valid not asserted M / STEPS_PER_CYCLE cycles after in_valid");
    endtask

    task automatic check_outputs(input string tag);
        for (int j = 0; j < M; j++) begin
            if (out_pivot_bit[j] !== expected_pivot_bit[j])
                fail($sformatf("%s: pivot_bit[%0d] got=%08h exp=%08h",
                               tag, j, out_pivot_bit[j], expected_pivot_bit[j]));
            if (out_pivot_mask[j] !== expected_pivot_mask[j])
                fail($sformatf("%s: pivot_mask[%0d] got=%08h exp=%08h",
                               tag, j, out_pivot_mask[j], expected_pivot_mask[j]));
        end
        if (out_n_logical !== expected_n_logical)
            fail($sformatf("%s: N_L got=%0d exp=%0d",
                           tag, out_n_logical, expected_n_logical));
        if (out_cluster_valid !== expected_cluster_valid)
            fail($sformatf("%s: cluster_valid got=%0b exp=%0b",
                           tag, out_cluster_valid, expected_cluster_valid));
    endtask

    function automatic logic [WIDTH-1:0] bit_at(input int position);
        logic [WIDTH-1:0] v;
        v = '0;
        v[position] = 1'b1;
        return v;
    endfunction

    logic [31:0] n_logical_before;

    initial begin
        rnd_state = 32'h2026_0817;

        // ---- 1. after reset b is all ones: the first column is independent ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0]     = bit_at(5);
        run_transaction();
        check_outputs("reset");
        if (out_pivot_bit[0] !== bit_at(5))
            fail("reset: first column must pivot (b resets to ALL ONES)");
        step();

        // ---- 2. all independent ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        for (int j = 0; j < M; j++) in_M_prime[j] = bit_at(1 + j);
        run_transaction();
        check_outputs("all-independent");
        for (int j = 0; j < M; j++)
            if (out_pivot_bit[j] === '0)
                fail($sformatf("all-independent: column %0d produced no pivot", j));
        step();

        // ---- 3. all dependent: those rows were just pivoted ----
        drive_idle();
        in_det_mask_final = '1;
        for (int j = 0; j < M; j++) in_M_prime[j] = bit_at(1 + j);
        run_transaction();
        check_outputs("all-dependent");
        for (int j = 0; j < M; j++)
            if (out_pivot_bit[j] !== '0)
                fail($sformatf("all-dependent: column %0d produced a pivot", j));
        step();

        // ---- 4. row-op chain ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(6) | bit_at(7);
        in_M_prime[1] = bit_at(6) | bit_at(7);
        run_transaction();
        check_outputs("row-op chain");
        if (out_pivot_bit[0] !== bit_at(6))
            fail("row-op chain: column 0 must pivot at row 6");
        if (out_pivot_mask[0] !== bit_at(7))
            fail("row-op chain: its mask must be row 7");
        step();

        // ---- 5. N_L via the parity term alone ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(9);
        in_L_new[0]   = 2'b01;                // records b_L[0] at row 9
        run_transaction();
        check_outputs("N_L parity setup");
        step();

        n_logical_before = out_n_logical;
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(9);            // dependent; parity 1, L_new 0
        run_transaction();
        check_outputs("N_L parity term");
        if (out_n_logical !== n_logical_before + 1)
            fail("N_L must increment on the parity term alone");
        step();

        // ---- 6. N_L via the L_new term alone ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(11);           // no L_new, so b_L stays 0
        run_transaction();
        check_outputs("N_L L_new setup");
        step();

        n_logical_before = out_n_logical;
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(11);           // parity 0
        in_L_new[0]   = 2'b10;                // L_new 1
        run_transaction();
        check_outputs("N_L L_new term");
        if (out_n_logical !== n_logical_before + 1)
            fail("N_L must increment on the L_new term alone");
        step();

        // ---- 7. both terms set: they cancel, no logical error ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(13);
        in_L_new[0]   = 2'b01;
        run_transaction();
        check_outputs("N_L cancel setup");
        step();

        n_logical_before = out_n_logical;
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(13);           // parity 1
        in_L_new[0]   = 2'b01;                // and L_new 1
        run_transaction();
        check_outputs("N_L cancel");
        if (out_n_logical !== n_logical_before)
            fail("N_L must NOT move when the parity and L_new terms cancel");
        step();

        // ---- 8. s' transformation, hit and miss ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(20) | bit_at(21);
        in_s_new      = bit_at(20);           // the pivot row itself
        run_transaction();
        check_outputs("s' hit");
        step();

        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(24) | bit_at(25);
        run_transaction();
        check_outputs("s' miss");
        step();

        // ---- 8b. cluster validity: the three ways the AND can be decided ----
        // explicit assertions beside the reference comparison, so a validity
        // computed with the wrong operand cannot pass by agreeing with it

        // (i) a pivot-free row still carrying a syndrome bit -> not valid
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_s_new          = bit_at(30);
        run_transaction();
        check_outputs("validity: unexplained syndrome");
        if (out_cluster_valid !== 1'b0)
            fail("validity: a pivot-free row with s' set must read NOT valid");
        step();

        // (ii) the same syndrome bit on a row that gets a pivot -> valid
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0]     = bit_at(30);
        in_s_new          = bit_at(30);
        run_transaction();
        check_outputs("validity: explained syndrome");
        if (out_cluster_valid !== 1'b1)
            fail("validity: a pivoted row must not make the cluster invalid");
        step();

        // (iii) an unexplained syndrome bit outside det_mask -> still valid
        apply_reset();
        drive_idle();
        in_det_mask_final = bit_at(0) | bit_at(1) | bit_at(2) | bit_at(3);
        in_M_prime[0]     = bit_at(0);
        in_s_new          = bit_at(30);            // outside det_mask
        run_transaction();
        check_outputs("validity: foreign syndrome");
        if (out_cluster_valid !== 1'b1)
            fail("validity: a syndrome bit outside det_mask must not count");
        step();

        // ---- 9. short transaction ----
        apply_reset();
        drive_idle();
        in_det_mask_final = '1;
        in_M_prime[0] = bit_at(2);
        run_transaction();
        check_outputs("short transaction");
        for (int j = 1; j < M; j++) begin
            if (out_pivot_bit[j] !== '0)
                fail($sformatf("short: unused slot %0d produced a pivot", j));
            if (out_pivot_mask[j] !== '0)
                fail($sformatf("short: unused slot %0d produced a mask", j));
        end
        if (out_n_logical !== '0)
            fail("short: unused slots must not move N_L");
        step();

        // ---- 10. randomised ----
        apply_reset();
        for (int trial = 0; trial < 400; trial++) begin
            // periodic reset, so the run does not saturate into all-dependent
            if (trial % 40 == 0) apply_reset();

            drive_idle();
            // a det_mask below the whole space: outside rows must never become pivots
            for (int i = 0; i < WIDTH; i++)
                in_det_mask_final[i] = (rnd() % 4) != 0;

            for (int j = 0; j < M; j++) begin
                if (rnd() % 8 == 0) continue;          // leave the slot unused
                for (int i = 0; i < WIDTH; i++)
                    if (in_det_mask_final[i] && (rnd() % 100) < 25)
                        in_M_prime[j][i] = 1'b1;
                for (int l = 0; l < NLOG; l++)
                    in_L_new[j][l] = rnd() % 2;
            end
            for (int i = 0; i < WIDTH; i++)
                if (in_det_mask_final[i] && (rnd() % 100) < 10)
                    in_s_new[i] = 1'b1;

            run_transaction();
            check_outputs($sformatf("random trial %0d", trial));
            step();
        end

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_Stage2Classify: PASS");
        else $display("tb_Stage2Classify: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
