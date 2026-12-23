// tb_Stage1MergeExtend.sv - directed + randomised testbench for Stage1MergeExtend
// (mirror of emulator/tests/pge/rref/test_stage1_merge_extend.cpp).
//
// Stage 1 with a real BankedRAM.  A reference model (ref_T / ref_dm) replays the
// spec for every transaction; the extension is checked through the read path
// (checks re-touched across transactions).  BANKS=4 DEPTH=4 WIDTH=16 M=4
// NCLUST=6 NLOG=2, a fault's checks in distinct banks.  Cases: reset, n=1, n=M,
// short after full (unused M'_i / L_new_i zero), the same new check twice, merge,
// in_valid gap, an old check on the last fault, 40 random transactions.  A
// transaction may name live slots only (every name goes through live[]).
// Self-checking, PASS/FAIL for Verilator / XSim.
`timescale 1ns / 1ps

module tb_Stage1MergeExtend;

    localparam int BANKS  = 4;
    localparam int DEPTH  = 4;
    localparam int WIDTH  = BANKS * DEPTH;
    localparam int M      = 4;
    localparam int NCLUST = 6;
    localparam int NLOG   = 2;
    localparam int ADDR_W = 2;

    logic clk;
    logic rst;
    initial begin clk = 1'b0; forever #5 clk = ~clk; end

    logic                  in_valid, in_last;
    logic [WIDTH-1:0]      in_M, in_s_new;
    logic [NCLUST-1:0]     in_c_idx;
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
    localparam int SLOT_W = $clog2(NCLUST);
    logic [SLOT_W-1:0]     in_slot;       // the surviving slot of the transaction
    int                    live [NCLUST]; // random part: the slot cluster c lives in
    logic [NCLUST-1:0]     named_all;
    logic [NLOG-1:0]       in_L_new;

    logic                        out_valid;
    logic [M-1:0][WIDTH-1:0]     out_M_prime;
    logic [WIDTH-1:0]            out_det_mask_final, out_s_new;
    logic [NCLUST-1:0]           out_c_idx;
    logic [M-1:0][NLOG-1:0]      out_L_new;

    logic [BANKS-1:0]             rd_en, wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] rd_addr, wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  rd_data, wr_data;

    int errors = 0;

    // local xorshift PRNG (XSim rejects seeded $urandom; same stimulus in Verilator and XSim)
    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    Stage1MergeExtend #(.BANKS(BANKS), .DEPTH(DEPTH), .M(M),
                        .NCLUST(NCLUST), .NLOG(NLOG)) dut (
        .clk, .rst, .in_valid, .in_last, .in_M, .in_c_idx, .in_slot, .in_named, .in_s_new, .in_L_new,
        .out_valid, .out_M_prime, .out_det_mask_final, .out_s_new, .out_c_idx,
        .out_L_new,
        .rd_en, .rd_addr, .rd_data, .wr_en, .wr_addr, .wr_data);

    BankedRAM #(.BANKS(BANKS), .DEPTH(DEPTH), .WIDTH(WIDTH)) ram (
        .clk, .rd_en, .rd_addr, .rd_data, .wr_en, .wr_addr, .wr_data);

    // ------------------------------------------------------------------
    // stimulus for one transaction
    // ------------------------------------------------------------------
    int                st_n;
    logic [WIDTH-1:0]  st_M     [M];
    logic [NCLUST-1:0] st_c_idx [M];
    logic [WIDTH-1:0]  st_s_new [M];
    logic [NLOG-1:0]   st_L_new [M];

    // expected outputs
    logic [WIDTH-1:0]  exp_Mp [M];
    logic [NLOG-1:0]   exp_L  [M];
    logic [WIDTH-1:0]  exp_dmf, exp_s;
    logic [NCLUST-1:0] exp_c;

    // reference state
    logic [WIDTH-1:0] ref_T  [WIDTH];
    logic [WIDTH-1:0] ref_dm [NCLUST];

    // reference scratch (module scope: XSim dislikes array locals in tasks)
    logic [WIDTH-1:0]  rf_merge, rf_allnew, rf_alls;
    logic [NCLUST-1:0] rf_allc;
    logic [WIDTH-1:0]  rf_new [M];
    logic [WIDTH-1:0]  rf_raw [M];

    task automatic ref_reset();
        for (int k = 0; k < WIDTH;  k++) ref_T[k]  = '0;
        for (int c = 0; c < NCLUST; c++) ref_dm[c] = '0;
    endtask

    // replay the spec for the transaction in st_*, filling exp_*
    task automatic ref_run();
        rf_merge = '0; rf_allnew = '0; rf_alls = '0; rf_allc = '0;
        for (int i = 0; i < M; i++) begin
            rf_new[i] = '0; rf_raw[i] = '0; exp_Mp[i] = '0; exp_L[i] = '0;
        end

        for (int i = 0; i < st_n; i++) begin
            for (int c = 0; c < NCLUST; c++)
                if (st_c_idx[i][c]) rf_merge = rf_merge | ref_dm[c];

            rf_new[i] = st_M[i] & ~rf_merge;
            for (int k = 0; k < WIDTH; k++)
                if (st_M[i][k] && rf_merge[k]) rf_raw[i] = rf_raw[i] ^ ref_T[k];

            rf_allnew = rf_allnew | rf_new[i];
            rf_alls   = rf_alls   | st_s_new[i];
            rf_allc   = rf_allc   | st_c_idx[i];
            exp_L[i]  = st_L_new[i];

            // extension: a new column becomes e_k
            for (int k = 0; k < WIDTH; k++)
                if (rf_new[i][k]) begin ref_T[k] = '0; ref_T[k][k] = 1'b1; end
        end

        exp_dmf = rf_merge | rf_allnew;
        for (int i = 0; i < M; i++)
            exp_Mp[i] = (rf_raw[i] ^ rf_new[i]) & exp_dmf;
        exp_s = rf_alls & rf_allnew;   // only new rows take a raw syndrome bit
        exp_c = rf_allc;

        for (int c = 0; c < NCLUST; c++)
            if (rf_allc[c]) ref_dm[c] = exp_dmf;
    endtask

    // ------------------------------------------------------------------
    // driving
    // ------------------------------------------------------------------
    task automatic fail(input string what);
        errors++;
        $display("  MISMATCH %s", what);
    endtask

    task automatic idle();
        in_valid = 1'b0; in_last = 1'b0;
        in_M = '0; in_c_idx = '0; in_s_new = '0; in_L_new = '0;
    endtask

    task automatic step();
        @(posedge clk);
        #1;
    endtask

    task automatic do_reset();
        idle();
        rst = 1'b1; step();
        rst = 1'b0; step();
        ref_reset();
    endtask

    // drive st_* and return the cycle count from first fault to out_valid
    task automatic run_txn(input int gap_after, output int cycles);
        cycles = 0;
        // the surviving slot (same on every beat): the lowest slot named
        named_all = '0;
        for (int i = 0; i < st_n; i++) named_all = named_all | st_c_idx[i];
        in_slot = '0;
        for (int c = NCLUST - 1; c >= 0; c--) if (named_all[c]) in_slot = SLOT_W'(c);
        for (int i = 0; i < st_n; i++) begin
            in_valid = 1'b1;
            in_last  = (i == st_n - 1);
            in_M     = st_M[i];
            in_c_idx = st_c_idx[i];
            in_s_new = st_s_new[i];
            in_L_new = st_L_new[i];
            step(); cycles++;
            idle();
            if (i == gap_after) begin step(); cycles++; end
        end
        while (!out_valid) begin
            step(); cycles++;
            if (cycles > 200) begin fail("transaction never completed"); break; end
        end
    endtask

    task automatic check_outputs(input string tag);
        for (int i = 0; i < M; i++) begin
            if (out_M_prime[i] !== exp_Mp[i])
                fail($sformatf("%s: M'[%0d] got=%04h exp=%04h",
                               tag, i, out_M_prime[i], exp_Mp[i]));
            if (out_L_new[i] !== exp_L[i])
                fail($sformatf("%s: L_new[%0d] got=%02h exp=%02h",
                               tag, i, out_L_new[i], exp_L[i]));
        end
        if (out_det_mask_final !== exp_dmf)
            fail($sformatf("%s: det_mask_final got=%04h exp=%04h",
                           tag, out_det_mask_final, exp_dmf));
        if (out_s_new !== exp_s)
            fail($sformatf("%s: s_new got=%04h exp=%04h", tag, out_s_new, exp_s));
        if (out_c_idx !== exp_c)
            fail($sformatf("%s: c_idx got=%02h exp=%02h", tag, out_c_idx, exp_c));
    endtask

    // clear the stimulus slots so a short transaction cannot reuse stale ones
    task automatic clear_stim();
        st_n = 0;
        for (int i = 0; i < M; i++) begin
            st_M[i] = '0; st_c_idx[i] = '0; st_s_new[i] = '0; st_L_new[i] = '0;
        end
    endtask

    // one fault: at most one check per bank (the banking rule)
    function automatic logic [WIDTH-1:0] gen_fault();
        logic [WIDTH-1:0] mm;
        mm = '0;
        for (int b = 0; b < BANKS; b++)
            if (rnd() % 2) mm[(rnd() % DEPTH) * BANKS + b] = 1'b1;
        if (mm == '0) mm[rnd() % WIDTH] = 1'b1;
        return mm;
    endfunction

    int cyc;

    initial begin
        rnd_state = 32'h2026_0816;
        do_reset();

        // ---- 1. reset ----
        if (out_valid !== 1'b0) fail("reset: out_valid high");
        if (rd_en !== '0)       fail("reset: rd_en not quiet");
        if (wr_en !== '0)       fail("reset: wr_en not quiet");

        // ---- 2. n = 1 ----
        clear_stim();
        st_n = 1; st_M[0] = 16'h0021; st_s_new[0] = 16'h0001; st_L_new[0] = 2'b01;
        st_c_idx[0] = 6'b000001;
        ref_run(); run_txn(-1, cyc); check_outputs("n=1");
        if (cyc != 1) fail($sformatf("n=1: cycles got=%0d exp=1", cyc));
        step();

        // ---- 3. n = M ----
        clear_stim();
        st_n = 4;
        st_M[0] = 16'h0042; st_M[1] = 16'h0084; st_M[2] = 16'h0108;
        st_M[3] = 16'h4200;
        st_s_new[1] = 16'h0080; st_L_new[0] = 2'b10; st_L_new[3] = 2'b11;
        for (int i = 0; i < 4; i++) st_c_idx[i] = 6'b000010;
        ref_run(); run_txn(-1, cyc); check_outputs("n=M");
        if (cyc != M) fail($sformatf("n=M: cycles got=%0d exp=%0d", cyc, M));
        step();

        // ---- 4. short transaction after a full one ----
        clear_stim();
        // checks 4 and 10 are fresh, so cluster 2 alone is a closed c_idx
        st_n = 2; st_M[0] = 16'h0010; st_M[1] = 16'h0400; st_L_new[0] = 2'b01;
        st_c_idx[0] = 6'b000100; st_c_idx[1] = 6'b000100;
        ref_run(); run_txn(-1, cyc); check_outputs("short-after-full");
        for (int i = 2; i < M; i++) begin
            if (out_M_prime[i] !== '0)
                fail($sformatf("short: unused M'[%0d] not zero", i));
            if (out_L_new[i] !== '0)
                fail($sformatf("short: unused L_new[%0d] not zero", i));
        end
        step();

        // ---- 5. the same new check touched by two faults ----
        clear_stim();
        st_n = 2; st_M[0] = 16'h0800; st_M[1] = 16'h1800;   // bit 11 in both; 12 is fresh
        st_c_idx[0] = 6'b001000; st_c_idx[1] = 6'b001000;
        ref_run(); run_txn(-1, cyc); check_outputs("repeated-new-check");
        if (out_M_prime[0][11] !== 1'b1) fail("repeated: fault 0 missing e_k");
        if (out_M_prime[1][11] !== 1'b1) fail("repeated: fault 1 missing e_k");
        step();

        // ---- 6. merge: select clusters populated above ----
        clear_stim();
        st_n = 2;
        st_M[0] = 16'h0021; st_c_idx[0] = 6'b000001;
        st_M[1] = 16'h0042; st_c_idx[1] = 6'b000010;
        ref_run(); run_txn(-1, cyc); check_outputs("merge");
        step();

        // ---- 7. in_valid gap mid-stream ----
        clear_stim();
        st_n = 3;
        st_M[0] = 16'h2004; st_M[1] = 16'h0408; st_M[2] = 16'h8100;
        st_L_new[1] = 2'b10;
        // checks 2, 3, 8 now live in slot 0 (case 6's survivor), 10 in slot 2, so a
        // closed c_idx names 0 and 2 beside the grown cluster 5
        for (int i = 0; i < 3; i++) st_c_idx[i] = 6'b100101;
        ref_run(); run_txn(0, cyc); check_outputs("gap");
        if (cyc != 4) fail($sformatf("gap: cycles got=%0d exp=4", cyc));
        step();

        // ---- 8. an old check on the last fault of a full transaction ----
        clear_stim();
        // check 7 lives in slot 0, so a closed c_idx names 0 beside 4: the setup
        // merges them and the main transaction reads column 7 as old on its last fault
        st_n = 1; st_M[0] = 16'h0080; st_c_idx[0] = 6'b010001;
        ref_run(); run_txn(-1, cyc); check_outputs("old-on-last: setup");
        step();

        clear_stim();
        st_n = 4;
        st_M[0] = 16'h0002; st_M[1] = 16'h0004; st_M[2] = 16'h0008;
        st_M[3] = 16'h0280;
        // bits 1, 2, 3, 7, 9 live in slot 0: 7 is old, c_idx names 0 beside 4
        for (int i = 0; i < 4; i++) st_c_idx[i] = 6'b010001;
        ref_run(); run_txn(-1, cyc); check_outputs("old-on-last");
        if (out_M_prime[3][7] !== 1'b1)
            fail("old-on-last: the last fault's old column was not read");
        step();

        // ---- 9. randomised ----
        // periodic reset (reference too): WIDTH=16 is absorbed in a few transactions
        for (int t = 0; t < 40; t++) begin
            if (t % 8 == 0) begin
                do_reset();
                for (int c = 0; c < NCLUST; c++) live[c] = c;
            end
            clear_stim();
            st_n = 1 + (rnd() % M);
            for (int i = 0; i < st_n; i++) begin
                st_M[i] = gen_fault();
                // every transaction touches at least the cluster being grown
                st_c_idx[i][live[rnd() % NCLUST]] = 1'b1;
                for (int r = 0; r < 2; r++)
                    if (rnd() % 2) st_c_idx[i][live[rnd() % NCLUST]] = 1'b1;
                // c_idx closure: name every cluster holding one of the fault's checks
                for (int c = 0; c < NCLUST; c++)
                    if ((ref_dm[c] & st_M[i]) != '0) st_c_idx[i][live[c]] = 1'b1;
                for (int r = 0; r < 3; r++) st_s_new[i][rnd() % WIDTH] = 1'b1;
                st_L_new[i] = rnd() % (1 << NLOG);
            end
            ref_run(); run_txn(-1, cyc);
            // every named cluster now lives in the survivor (run_txn's in_slot)
            for (int c = 0; c < NCLUST; c++)
                if (named_all[live[c]]) live[c] = int'(in_slot);
            check_outputs($sformatf("random t%0d", t));
            if (cyc != st_n)
                fail($sformatf("random t%0d: cycles got=%0d exp=%0d",
                               t, cyc, st_n));
            step();
        end

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_Stage1MergeExtend: PASS");
        else             $display("tb_Stage1MergeExtend: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
