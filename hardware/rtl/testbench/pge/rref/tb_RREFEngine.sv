// tb_RREFEngine.sv - replay a generated vector set through RREFEngine and
// compare against the Python golden model (the emulator's test_rref_engine.cpp
// replays the same directory).
//
// Vectors from hardware/verification/pge/rref/gen_rref_vectors.py: each
// transaction's inputs and the complete state of IncrementalRREFGlobal
// (algorithms/pge_jit/rref_global_hardware.py) after it.  After every
// transaction the engine's state is read by hierarchical reference (nothing
// visible to synthesis) and compared:
// M_T on every column inside a cluster's det_mask, b, b_L, s', N_L, det_mask.
// The store is filled with junk before every shot (no reset, nothing reads a
// column before extending it).  Protocol checks: out_valid a one-cycle pulse
// at a constant latency, verdict buses zero outside it, update_finish at or
// after out_valid.
`timescale 1ns / 1ps

module tb_RREFEngine;

    // VECTOR_DIR is prefixed to every rref_<name>.mem; the default resolves from
    // hardware/rtl.  Override with +vector_dir=<path/>; in XSim add the files to
    // the project and set it to "".  (A comment line here must not begin with
    // the word "verilator": it is read as a lint pragma.)
    parameter string VECTOR_DIR =
        "../verification/pge/rref/vectors/small_w64/";

    // --- from manifest.json of small_w64; override with -G (verilator) or -generic_top (xelab) ---
    parameter int BANKS          = 8;
    parameter int DEPTH          = 8;
    parameter int M              = 4;
    parameter int NCLUST         = 8;
    parameter int NLOG           = 2;
    parameter int N_TRANSACTIONS = 213;
    parameter int N_FAULTS_TOTAL = 529;
    localparam int SLOT_W = (NCLUST <= 1) ? 1 : $clog2(NCLUST);

    localparam int WIDTH   = BANKS * DEPTH;
    localparam int ADDR_W  = (DEPTH <= 1) ? 1 : $clog2(DEPTH);
    localparam int CNT_W   = $clog2(M + 1);

    // ========================================================================
    //  vector storage
    // ========================================================================
    // Indexed per TRANSACTION.
    logic [CNT_W-1:0]  txn_n_faults   [N_TRANSACTIONS];
    logic              txn_shot_start [N_TRANSACTIONS];
    logic [31:0]       exp_n_logical  [N_TRANSACTIONS];
    logic              exp_cluster_valid [N_TRANSACTIONS];
    logic [NCLUST-1:0] exp_c_idx      [N_TRANSACTIONS];
    logic [WIDTH-1:0]  exp_b          [N_TRANSACTIONS];
    logic [WIDTH-1:0]  exp_s_prime    [N_TRANSACTIONS];

    // Indexed per FAULT, all transactions concatenated.
    logic [WIDTH-1:0]  in_M_vec     [N_FAULTS_TOTAL];
    logic [NCLUST-1:0] in_c_idx_vec [N_FAULTS_TOTAL];
    logic [WIDTH-1:0]  in_s_new_vec [N_FAULTS_TOTAL];
    logic [NLOG-1:0]   in_L_new_vec [N_FAULTS_TOTAL];
    logic              in_last_vec  [N_FAULTS_TOTAL];
    logic [SLOT_W-1:0] in_slot_vec  [N_FAULTS_TOTAL];   // the surviving slot

    // Strided per transaction (indexing contract in gen_rref_vectors.py).
    logic [WIDTH-1:0] exp_b_L      [N_TRANSACTIONS * NLOG];
    logic [WIDTH-1:0] exp_det_mask [N_TRANSACTIONS * NCLUST];
    logic [WIDTH-1:0] exp_M_T      [N_TRANSACTIONS * WIDTH];

    // first fault line of each transaction (the one non-fixed stride)
    int first_fault_of [N_TRANSACTIONS];

    string vector_dir;

    task automatic load_vectors();
        int running_total;

        vector_dir = VECTOR_DIR;
        void'($value$plusargs("vector_dir=%s", vector_dir));
        $display("tb_RREFEngine: vectors from '%s'", vector_dir);

        $readmemb({vector_dir, "rref_txn_n_faults.mem"},      txn_n_faults);
        $readmemb({vector_dir, "rref_txn_shot_start.mem"},    txn_shot_start);
        $readmemb({vector_dir, "rref_in_M.mem"},              in_M_vec);
        $readmemb({vector_dir, "rref_in_c_idx.mem"},          in_c_idx_vec);
        $readmemb({vector_dir, "rref_in_s_new.mem"},          in_s_new_vec);
        $readmemb({vector_dir, "rref_in_L_new.mem"},          in_L_new_vec);
        $readmemb({vector_dir, "rref_in_last.mem"},           in_last_vec);
        $readmemb({vector_dir, "rref_in_slot.mem"},           in_slot_vec);
        $readmemb({vector_dir, "rref_exp_n_logical.mem"},     exp_n_logical);
        $readmemb({vector_dir, "rref_exp_cluster_valid.mem"}, exp_cluster_valid);
        $readmemb({vector_dir, "rref_exp_c_idx.mem"},         exp_c_idx);
        $readmemb({vector_dir, "rref_exp_b.mem"},             exp_b);
        $readmemb({vector_dir, "rref_exp_s_prime.mem"},       exp_s_prime);
        $readmemb({vector_dir, "rref_exp_b_L.mem"},           exp_b_L);
        $readmemb({vector_dir, "rref_exp_det_mask.mem"},      exp_det_mask);
        $readmemb({vector_dir, "rref_exp_M_T.mem"},           exp_M_T);

        running_total = 0;
        for (int t = 0; t < N_TRANSACTIONS; t++) begin
            first_fault_of[t] = running_total;
            running_total     = running_total + int'(txn_n_faults[t]);
        end

        // $readmemb under-fills silently: check the counts against the geometry
        if (running_total !== N_FAULTS_TOTAL)
            $fatal(1, "vector set mismatch: per-transaction fault counts sum to %0d, but N_FAULTS_TOTAL is %0d — check the geometry block against manifest.json",
                   running_total, N_FAULTS_TOTAL);
        if (txn_shot_start[0] !== 1'b1)
            $fatal(1, "vector set mismatch: transaction 0 is not a shot start — VECTOR_DIR is probably wrong or the files did not load");
    endtask

    // ========================================================================
    //  DUT
    // ========================================================================
    logic clk;
    logic rst;
    initial begin clk = 1'b0; forever #5 clk = ~clk; end

    logic              in_valid, in_last;
    logic [WIDTH-1:0]  in_M, in_s_new;
    logic [NCLUST-1:0] in_c_idx;
    logic [SLOT_W-1:0] in_slot;
    logic [NLOG-1:0]   in_L_new;
    logic [NCLUST-1:0][SLOT_W:0] in_named;

    // the named list for a one-hot slot vector: one entry per set bit, {slot, valid}
    always_comb begin
        int n;
        n = 0;
        in_named = '0;
        for (int c = 0; c < NCLUST; c++)
            if (in_c_idx[c]) begin
                in_named[n] = {SLOT_W'(c), 1'b1};
                n++;
            end
    end

    logic              out_valid, out_cluster_valid, out_update_finish;
    logic [31:0]       out_n_logical;
    logic [NCLUST-1:0] out_c_idx;

    RREFEngine #(.BANKS(BANKS), .DEPTH(DEPTH), .M(M),
                 .NCLUST(NCLUST), .NLOG(NLOG)) dut (
        .clk, .rst,
        .in_valid, .in_last, .in_M, .in_c_idx, .in_slot, .in_named, .in_s_new, .in_L_new,
        .out_valid, .out_n_logical, .out_cluster_valid, .out_c_idx,
        .out_update_finish);

    // ========================================================================
    //  the column store, viewed in pi order
    // ========================================================================
    // pi(c) = offset*BANKS + bank: a generate loop (hierarchical references into a
    // generate block need constant indices) undoes the hardware's bit-slice wiring.
    logic [WIDTH-1:0] store_column [WIDTH];

    genvar gk;
    generate
        for (gk = 0; gk < WIDTH; gk++) begin : g_column_view
            assign store_column[gk] =
                dut.column_store.g_bank[gk % BANKS].mem[gk / BANKS];
        end
    endgenerate

    // Junk fill before every shot (an uninitialised LUTRAM): the replay must not
    // depend on it.  One strobe-fired process per column (constant generate indices).
    logic        junk_strobe = 1'b0;
    logic [31:0] junk_seed   = 32'h5EED_0001;
    generate
        for (gk = 0; gk < WIDTH; gk++) begin : g_junk
            always @(posedge junk_strobe)
                dut.column_store.g_bank[gk % BANKS].mem[gk / BANKS] =
                    WIDTH'({2{junk_seed ^ (32'h9E37_79B9 * 32'(gk + 1))}});
        end
    endgenerate

    task automatic fill_junk();
        junk_seed   = junk_seed * 32'd1664525 + 32'd1013904223;
        junk_strobe = 1'b1; #1;
        junk_strobe = 1'b0;
    endtask

    // ========================================================================
    //  failure reporting
    // ========================================================================
    int errors = 0;
    localparam int MAX_REPORTED = 20;

    task automatic fail(input string what);
        errors++;
        if (errors <= MAX_REPORTED)      $display("  FAIL: %s", what);
        else if (errors == MAX_REPORTED + 1)
            $display("  ... further failures suppressed");
    endtask

    // ========================================================================
    //  driving
    // ========================================================================
    task automatic step();
        @(posedge clk);
        #1;
    endtask

    task automatic drive_idle();
        in_valid = 1'b0;
        in_last  = 1'b0;
        in_M     = '0;
        in_c_idx = '0;
        in_s_new = '0;
        in_L_new = '0;
    endtask

    task automatic apply_reset();
        drive_idle();
        rst = 1'b1; step();
        rst = 1'b0; drive_idle();
    endtask

    // the verdict buses must read zero on every cycle out_valid is low
    task automatic check_verdict_gated(input string where);
        if (!out_valid) begin
            if (out_n_logical !== '0)
                fail($sformatf("%s: n_logical not zero while out_valid is low",
                               where));
            if (out_cluster_valid !== 1'b0)
                fail($sformatf("%s: cluster_valid not zero while out_valid is low",
                               where));
            if (out_c_idx !== '0)
                fail($sformatf("%s: c_idx not zero while out_valid is low",
                               where));
        end
    endtask

    // ========================================================================
    //  state comparison, by hierarchical reference
    // ========================================================================
    // Field for field the model's state; names match IncrementalRREFGlobal's attributes.
    task automatic compare_state(input int transaction);
        logic [WIDTH-1:0] in_cluster, got_row, got_union, exp_union;
        if (dut.stage2.n_logical_errors !== exp_n_logical[transaction])
            fail($sformatf("txn %0d: N_L got=%0d exp=%0d", transaction,
                           dut.stage2.n_logical_errors,
                           exp_n_logical[transaction]));

        if (dut.stage2.b !== exp_b[transaction])
            fail($sformatf("txn %0d: b\n      got=%b\n      exp=%b",
                           transaction, dut.stage2.b, exp_b[transaction]));

        if (dut.stage2.s_prime !== exp_s_prime[transaction])
            fail($sformatf("txn %0d: s_prime\n      got=%b\n      exp=%b",
                           transaction, dut.stage2.s_prime,
                           exp_s_prime[transaction]));

        for (int l = 0; l < NLOG; l++)
            if (dut.stage2.b_L[l] !== exp_b_L[transaction*NLOG + l])
                fail($sformatf("txn %0d: b_L[%0d]\n      got=%b\n      exp=%b",
                               transaction, l, dut.stage2.b_L[l],
                               exp_b_L[transaction*NLOG + l]));

        // The model keeps a merged mask in every participating slot, the engine in
        // the survivor only: a slot holds nothing or exactly the model's mask, and
        // the union over slots must match.
        got_union = '0; exp_union = '0;
        for (int c = 0; c < NCLUST; c++) begin
            got_row = '0;
            for (int k = 0; k < WIDTH; k++)
                if (dut.stage1.absorbed[k] && dut.stage1.check_label[k] == SLOT_W'(c))
                    got_row[k] = 1'b1;
            got_union = got_union | got_row;
            exp_union = exp_union | exp_det_mask[transaction*NCLUST + c];
            if (got_row != '0 && got_row !== exp_det_mask[transaction*NCLUST + c])
                fail($sformatf("txn %0d: det_mask[%0d]\n      got=%b\n      exp=%b",
                               transaction, c, got_row,
                               exp_det_mask[transaction*NCLUST + c]));
        end
        if (got_union !== exp_union)
            fail($sformatf("txn %0d: union of det_mask\n      got=%b\n      exp=%b",
                           transaction, got_union, exp_union));

        // only columns inside some cluster's det_mask are defined (the rest is junk)
        in_cluster = '0;
        for (int c = 0; c < NCLUST; c++)
            in_cluster = in_cluster | exp_det_mask[transaction*NCLUST + c];
        for (int k = 0; k < WIDTH; k++)
            if (in_cluster[k] && store_column[k] !== exp_M_T[transaction*WIDTH + k])
                fail($sformatf("txn %0d: M_T[%0d]\n      got=%b\n      exp=%b",
                               transaction, k, store_column[k],
                               exp_M_T[transaction*WIDTH + k]));
    endtask

    // ========================================================================
    //  replay
    // ========================================================================
    // The verdict latency is a fixed pipeline property: requiring it constant
    // catches a stage quietly gaining or losing a cycle.
    int observed_latency;
    int first_latency = -1;

    task automatic replay_transaction(input int transaction);
        int n_faults, first_fault, line, sweep_cycles;
        logic committed;
        string where;

        where = $sformatf("txn %0d", transaction);

        if (txn_shot_start[transaction]) begin
            fill_junk();      // the store is not reset: prove nothing depends on it
            apply_reset();
        end

        n_faults    = int'(txn_n_faults[transaction]);
        first_fault = first_fault_of[transaction];

        for (int f = 0; f < n_faults; f++) begin
            line     = first_fault + f;
            in_valid = 1'b1;
            in_last  = in_last_vec[line];
            in_M     = in_M_vec[line];
            in_c_idx = in_c_idx_vec[line];
            in_slot  = in_slot_vec[line];
            in_s_new = in_s_new_vec[line];
            in_L_new = in_L_new_vec[line];
            step();
            drive_idle();
            check_verdict_gated($sformatf("%s during streaming", where));
        end

        // wait for the verdict; the bound only turns a hang into a failure
        observed_latency = 0;
        while (!out_valid) begin
            if (out_update_finish)
                fail($sformatf("%s: update_finish arrived BEFORE out_valid",
                               where));
            check_verdict_gated($sformatf("%s before out_valid", where));
            step();
            observed_latency++;
            if (observed_latency > 8) begin
                fail($sformatf("%s: out_valid never arrived", where));
                return;
            end
        end

        // sample the verdict on its one valid cycle
        if (out_n_logical !== exp_n_logical[transaction])
            fail($sformatf("%s: out_n_logical got=%0d exp=%0d", where,
                           out_n_logical, exp_n_logical[transaction]));
        if (out_cluster_valid !== exp_cluster_valid[transaction])
            fail($sformatf("%s: out_cluster_valid got=%0b exp=%0b", where,
                           out_cluster_valid, exp_cluster_valid[transaction]));
        if (out_c_idx !== exp_c_idx[transaction])
            fail($sformatf("%s: out_c_idx got=%b exp=%b", where,
                           out_c_idx, exp_c_idx[transaction]));

        if (first_latency < 0)
            first_latency = observed_latency;
        else if (observed_latency != first_latency)
            fail($sformatf("%s: out_valid latency %0d differs from %0d", where,
                           observed_latency, first_latency));

        // update_finish may coincide with out_valid (no pivots, one group); the last
        // write commits on the closing edge, so sample before every edge.
        committed = out_update_finish;
        step();
        if (out_valid) fail($sformatf("%s: out_valid is not a one-cycle pulse",
                                      where));

        sweep_cycles = 0;
        while (!committed) begin
            check_verdict_gated($sformatf("%s during the sweep", where));
            committed = out_update_finish;
            step();
            if (!committed) begin
                sweep_cycles++;
                if (sweep_cycles > 4*DEPTH + 16) begin
                    fail($sformatf("%s: update_finish never arrived", where));
                    return;
                end
            end
        end
        if (out_update_finish)
            fail($sformatf("%s: update_finish is not a one-cycle pulse", where));

        compare_state(transaction);
    endtask

    initial begin
        load_vectors();
        $display("tb_RREFEngine: width %0d  banks %0d  depth %0d  m %0d  C %0d  L %0d",
                 WIDTH, BANKS, DEPTH, M, NCLUST, NLOG);
        $display("tb_RREFEngine: %0d transactions, %0d faults",
                 N_TRANSACTIONS, N_FAULTS_TOTAL);

        apply_reset();
        for (int t = 0; t < N_TRANSACTIONS; t++) replay_transaction(t);

        $display("  out_valid arrives %0d cycles after the final fault beat",
                 first_latency);
        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_RREFEngine: PASS");
        else $display("tb_RREFEngine: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
