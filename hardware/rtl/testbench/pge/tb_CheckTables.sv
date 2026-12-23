// tb_CheckTables.sv - self-checking testbench for CheckTables (mirror of
// emulator/tests/pge/test_check_tables.cpp).
//
// Reference arrays available / dp / owner updated by the documented rules; after
// every operation the stored words (hierarchical reads of the RegFileRAMs) and
// the read ports must equal them.  DEPTH=6 DMAX=5 VW_W=8 SLOT_W=3; image from
// ct_available.mem (gen_check_tables_mems.py): run with CWD = testbench/pge.
// Cases: walk, bit clears with upd_still_available, dp min and owner, seed,
// reads during a write, 400 random operations, a final walk restores the image.
`timescale 1ns / 1ps

module tb_CheckTables;

    localparam int DEPTH = 6, DMAX = 5, VW_W = 8, SLOT_W = 3;
    localparam int ADDR_W = 3, POS_W = 3;
    localparam logic [VW_W-1:0] INF = '1;

    logic clk;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic [ADDR_W-1:0] rd_offset, owner_offset, upd_offset, seed_offset, walk_offset;
    logic [DMAX-1:0]   available_word;
    logic [VW_W-1:0]   dp_word, upd_vw;
    logic [SLOT_W-1:0] owner_slot, upd_slot, seed_slot;
    logic [POS_W-1:0]  upd_position;
    logic              upd_valid, upd_still_available, seed_valid, walk_valid;

    CheckTables #(.DEPTH(DEPTH), .DMAX(DMAX), .VW_W(VW_W), .SLOT_W(SLOT_W),
                  .IMAGE_FILE("ct_available.mem")) dut (
        .clk(clk),
        .rd_offset(rd_offset), .available_word(available_word), .dp_word(dp_word),
        .owner_offset(owner_offset), .owner_slot(owner_slot),
        .upd_valid(upd_valid), .upd_offset(upd_offset), .upd_position(upd_position),
        .upd_vw(upd_vw), .upd_slot(upd_slot), .upd_still_available(upd_still_available),
        .seed_valid(seed_valid), .seed_offset(seed_offset), .seed_slot(seed_slot),
        .walk_valid(walk_valid), .walk_offset(walk_offset));

    int errors = 0;

    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        return rnd_state;
    endfunction

    // the image formula, same as gen_check_tables_mems.py
    function automatic logic [DMAX-1:0] image_row(input int o);
        logic [DMAX-1:0] w;
        w = '0;
        if (o == 4) w = DMAX'(1) << 2;
        else if (o != 5)
            for (int p = 0; p < DMAX; p++)
                if ((o * 7 + p * 3) % 5 < 3) w[p] = 1'b1;
        return w;
    endfunction

    // reference arrays
    logic [DMAX-1:0]   ref_avail [DEPTH];
    logic [VW_W-1:0]   ref_dp    [DEPTH];
    logic [SLOT_W-1:0] ref_owner [DEPTH];

    // Report one mismatch with scalars only.
    task automatic mismatch(input string tag, input int o, input int got,
                            input int exp, input string what);
        errors++;
        if (errors < 20) begin
            $display("  MISMATCH %s o=%0d %s", tag, o, what);
            $display("           got %0d exp %0d", got, exp);
        end
    endtask

    task automatic idle();
        upd_valid = 0; seed_valid = 0; walk_valid = 0;
        upd_offset = '0; upd_position = '0; upd_vw = '0; upd_slot = '0;
        seed_offset = '0; seed_slot = '0; walk_offset = '0;
    endtask

    // stored words vs reference
    task automatic check_tables(input string tag);
        int a_got, d_got, w_got, a_exp, d_exp, w_exp;
        for (int o = 0; o < DEPTH; o++) begin
            a_got = dut.u_available.mem[o]; a_exp = ref_avail[o];
            d_got = dut.u_dp.mem[o];        d_exp = ref_dp[o];
            w_got = dut.u_owner.mem[o];     w_exp = ref_owner[o];
            if (a_got !== a_exp) mismatch(tag, o, a_got, a_exp, "available");
            if (d_got !== d_exp) mismatch(tag, o, d_got, d_exp, "dp");
            if (w_got !== w_exp) mismatch(tag, o, w_got, w_exp, "owner");
        end
    endtask

    // read ports vs reference, every offset
    task automatic check_reads(input string tag);
        int a_got, d_got, w_got, a_exp, d_exp, w_exp;
        for (int o = 0; o < DEPTH; o++) begin
            rd_offset = o; owner_offset = o;
            #1;
            a_got = available_word; a_exp = ref_avail[o];
            d_got = dp_word;        d_exp = ref_dp[o];
            w_got = owner_slot;     w_exp = ref_owner[o];
            if (a_got !== a_exp) mismatch(tag, o, a_got, a_exp, "available_word");
            if (d_got !== d_exp) mismatch(tag, o, d_got, d_exp, "dp_word");
            if (w_got !== w_exp) mismatch(tag, o, w_got, w_exp, "owner_slot");
        end
    endtask

    task automatic walk(input string tag);
        // junk on the inactive inputs: the walk must not pick any of it up
        upd_offset = 1; upd_position = 1; upd_vw = 3; upd_slot = 5;
        seed_offset = 2; seed_slot = 6;
        for (int o = 0; o < DEPTH; o++) begin
            walk_valid = 1; walk_offset = o;
            @(posedge clk); #1;
        end
        idle();
        for (int o = 0; o < DEPTH; o++) begin
            ref_avail[o] = image_row(o); ref_dp[o] = INF; ref_owner[o] = '0;
        end
        check_tables(tag);
    endtask

    task automatic update(input int o, input int p, input logic [VW_W-1:0] vw,
                          input logic [SLOT_W-1:0] slot, input string tag);
        logic [DMAX-1:0] after_clear;
        int s_got, s_exp;
        upd_valid = 1; upd_offset = o; upd_position = p; upd_vw = vw; upd_slot = slot;
        #1;
        after_clear = ref_avail[o] & ~(DMAX'(1) << p);
        s_got = upd_still_available; s_exp = (after_clear != '0);
        if (s_got !== s_exp) mismatch(tag, o, s_got, s_exp, "upd_still_available");
        @(posedge clk); #1;
        idle();
        ref_avail[o] = after_clear;
        if (vw < ref_dp[o]) ref_dp[o] = vw;
        ref_owner[o] = slot;
        check_tables(tag);
    endtask

    task automatic seed(input int o, input logic [SLOT_W-1:0] slot, input string tag);
        seed_valid = 1; seed_offset = o; seed_slot = slot;
        @(posedge clk); #1;
        idle();
        ref_dp[o] = '0; ref_owner[o] = slot;
        check_tables(tag);
    endtask

    // lowest set bit of a word (DMAX if none)
    function automatic int lowest_bit(input logic [DMAX-1:0] w);
        int r;
        r = DMAX;
        for (int p = DMAX - 1; p >= 0; p--) if (w[p]) r = p;
        return r;
    endfunction

    logic [DMAX-1:0] w;
    int p, o, n_set, pick, kind;
    int old_avail, old_dp, old_owner, got;

    initial begin
        rnd_state = 32'h2026_1021;
        idle(); rd_offset = '0; owner_offset = '0;
        repeat (2) @(posedge clk); #1;

        // ---- 1. walk ----
        if (upd_still_available !== 1'b0) mismatch("idle", -1, upd_still_available, 0, "upd_still_available");
        walk("first walk");
        check_reads("after first walk");

        // ---- 2. clear bits one at a time on row 0, then the empty row ----
        w = ref_avail[0];
        while (w != '0) begin
            p = lowest_bit(w);
            update(0, p, 50, 1, $sformatf("clear row 0 bit %0d", p));
            w[p] = 1'b0;
        end
        if (ref_avail[0] !== '0) mismatch("row 0", 0, ref_avail[0], 0, "emptied");
        update(5, 1, 50, 1, "update on the empty row");

        // ---- 3. dp min and owner ----
        update(1, 0, 20, 2, "dp 20");
        got = dut.u_dp.mem[1];
        if (got !== 20) mismatch("dp 20", 1, got, 20, "dp");
        update(1, 1, 10, 3, "dp 10");
        got = dut.u_dp.mem[1];
        if (got !== 10) mismatch("dp 10", 1, got, 10, "dp");
        update(1, 2, 15, 4, "dp 15");
        got = dut.u_dp.mem[1];
        if (got !== 10) mismatch("dp 15", 1, got, 10, "dp keeps 10");
        got = dut.u_owner.mem[1];
        if (got !== 4) mismatch("dp 15", 1, got, 4, "owner follows");

        // ---- 4. seed ----
        old_avail = ref_avail[2];
        seed(2, 5, "seed row 2");
        got = dut.u_dp.mem[2];
        if (got !== 0) mismatch("seed", 2, got, 0, "dp");
        got = dut.u_owner.mem[2];
        if (got !== 5) mismatch("seed", 2, got, 5, "owner");
        got = dut.u_available.mem[2];
        if (got !== old_avail) mismatch("seed", 2, got, old_avail, "available untouched");

        // ---- 5. reads during a write return the old word ----
        o = 3;
        old_avail = ref_avail[o]; old_dp = ref_dp[o]; old_owner = ref_owner[o];
        p = lowest_bit(ref_avail[o]);
        upd_valid = 1; upd_offset = o; upd_position = p; upd_vw = 7; upd_slot = 6;
        rd_offset = o; owner_offset = o;
        #1;
        got = available_word;
        if (got !== old_avail) mismatch("during write", o, got, old_avail, "available_word old");
        got = dp_word;
        if (got !== old_dp) mismatch("during write", o, got, old_dp, "dp_word old");
        got = owner_slot;
        if (got !== old_owner) mismatch("during write", o, got, old_owner, "owner_slot old");
        @(posedge clk); #1;
        idle();
        ref_avail[o] = ref_avail[o] & ~(DMAX'(1) << p);
        if (7 < ref_dp[o]) ref_dp[o] = 7;
        ref_owner[o] = 6;
        #1;
        got = available_word;
        if (got !== ref_avail[o]) mismatch("after write", o, got, ref_avail[o], "available_word new");
        got = dp_word;
        if (got !== 7) mismatch("after write", o, got, 7, "dp_word new");
        got = owner_slot;
        if (got !== 6) mismatch("after write", o, got, 6, "owner_slot new");
        check_tables("after read-during-write");

        // ---- 6. random mix ----
        for (int i = 0; i < 400; i++) begin
            kind = rnd() % 10;
            if (kind == 0) begin
                walk($sformatf("random i=%0d walk", i));
                check_reads($sformatf("random i=%0d reads", i));
            end else if (kind <= 2) begin
                seed(rnd() % DEPTH, SLOT_W'(rnd() % (1 << SLOT_W)), $sformatf("random i=%0d seed", i));
            end else begin
                o = rnd() % DEPTH;
                w = ref_avail[o];
                if (w != '0 && (rnd() % 4) != 0) begin
                    // a set bit of the row: the pick-th one
                    n_set = 0;
                    for (int q = 0; q < DMAX; q++) if (w[q]) n_set++;
                    pick = rnd() % n_set;
                    p = 0;
                    for (int q = 0; q < DMAX; q++) begin
                        if (w[q]) begin
                            if (pick == 0) p = q;
                            pick--;
                        end
                    end
                end else begin
                    p = rnd() % DMAX;
                end
                update(o, p, VW_W'(rnd() % (1 << VW_W)), SLOT_W'(rnd() % (1 << SLOT_W)),
                       $sformatf("random i=%0d update", i));
            end
        end
        check_reads("after random mix");

        // ---- 7. final walk restores the image ----
        walk("final walk");
        check_reads("after final walk");
        for (int q = 0; q < DEPTH; q++) begin
            got = dut.u_available.mem[q];
            if (got !== image_row(q)) mismatch("final image", q, got, image_row(q), "row");
        end

        repeat (4) @(posedge clk);
        if (errors == 0) $display("tb_CheckTables: PASS");
        else $display("tb_CheckTables: FAIL (%0d mismatches)", errors);
        $finish;
    end

endmodule
