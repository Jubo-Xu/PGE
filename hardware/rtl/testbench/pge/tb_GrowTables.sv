// tb_GrowTables.sv - self-checking testbench for GrowTables (mirror of
// emulator/tests/pge/test_grow_tables.cpp).
//
// Reference: per-check arrays (available, dp, owner, has_available, owned), a
// slot per check and merged_into, updated by the documented rules; after every
// operation the stored values (hierarchical reads) and the read ports must equal
// them.  W=32 B=4 D=8 DMAX=5 VW_W=8 SLOT_W=3 (C=8) CHECKS_PER_FAULT=3 INDEX_W=5
// POS_W=3; images from gen_grow_tables_mems.py: run with CWD = testbench/pge.
// Cases as the C++ test (rst, seed + lookup, free updates, merge chain, old
// values in the write cycle, shot_reset walk, 400 random operations).
`timescale 1ns / 1ps

module tb_GrowTables;

    localparam int W = 32, B = 4, D = 8, DMAX = 5, VW_W = 8, SLOT_W = 3, C = 8;
    localparam int CPF = 3, INDEX_W = 5, POS_W = 3, ADDR_W = 3;
    localparam int CHECKS_BITS = CPF * (1 + INDEX_W), POS_BITS = CPF * POS_W;
    localparam logic [VW_W-1:0] INF = '1;
    localparam int N_FAULT = 40;

    logic clk;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic rst, shot_reset, walk_busy;
    logic [B-1:0][ADDR_W-1:0] rd_offset;
    logic [B-1:0][DMAX-1:0]   available_word;
    logic [B-1:0][VW_W-1:0]   dp_word;
    logic [SLOT_W-1:0]  slot, seed_slot;
    logic [W-1:0]       cluster_row, has_available, owned_checks, winner_mask;
    logic               seed_valid, upd_valid;
    logic [INDEX_W-1:0] seed_check;
    logic [CHECKS_BITS-1:0] winner_checks;
    logic [POS_BITS-1:0]    winner_positions;
    // the lookup answers per fault-word entry; owner_valid / owner_slot are the
    // per-bank view of the words on the inputs (the entry whose check is in bank b)
    logic [CPF-1:0]             entry_valid;
    logic [CPF-1:0][SLOT_W-1:0] entry_slot;
    logic [B-1:0]             owner_valid;
    logic [B-1:0][SLOT_W-1:0] owner_slot;
    always_comb begin
        owner_valid = '0; owner_slot = '0;
        for (int i = 0; i < CPF; i++)
            if (winner_checks[i * (1 + INDEX_W)]) begin
                owner_valid[winner_checks[i * (1 + INDEX_W) + 1 +: INDEX_W] % B] = entry_valid[i];
                owner_slot[winner_checks[i * (1 + INDEX_W) + 1 +: INDEX_W] % B]  = entry_slot[i];
            end
    end
    logic [VW_W-1:0] upd_vw;
    logic [C-1:0]    upd_partners;
    logic [CPF:0][SLOT_W:0] upd_named;

    // the named list for a one-hot slot vector: one entry per set bit, {slot, valid}
    always_comb begin
        int n;
        n = 0;
        upd_named = '0;
        for (int c = 0; c < C; c++)
            if (upd_partners[c]) begin
                upd_named[n] = {SLOT_W'(c), 1'b1};
                n++;
            end
    end

    GrowTables #(.WIDTH(W), .BANKS(B), .DMAX(DMAX), .VW_W(VW_W), .SLOT_W(SLOT_W),
                 .CHECKS_PER_FAULT(CPF), .INDEX_W(INDEX_W), .POS_W(POS_W),
                 .MEM_DIR("gt_")) dut (
        .clk(clk), .rst(rst), .shot_reset(shot_reset), .walk_busy(walk_busy),
        .rd_offset(rd_offset), .available_word(available_word), .dp_word(dp_word),
        .slot(slot), .cluster_row(cluster_row), .has_available(has_available),
        .owned_checks(owned_checks),
        .seed_valid(seed_valid), .seed_check(seed_check), .seed_slot(seed_slot),
        .winner_checks(winner_checks), .winner_positions(winner_positions),
        .owner_valid(entry_valid), .owner_slot(entry_slot), .winner_mask(winner_mask),
        .upd_valid(upd_valid), .upd_vw(upd_vw), .upd_named(upd_named));

    int errors = 0;
    int n_checks = 0;

    logic [31:0] rnd_state;
    function automatic logic [31:0] rnd();
        rnd_state = rnd_state ^ (rnd_state << 13);
        rnd_state = rnd_state ^ (rnd_state >> 17);
        rnd_state = rnd_state ^ (rnd_state << 5);
        rnd = rnd_state;
    endfunction

    // the image formula, same as gen_grow_tables_mems.py
    function automatic logic [DMAX-1:0] image_row(input int b, input int o);
        logic [DMAX-1:0] w;
        w = '0;
        if (o == 6) w = DMAX'(1) << 1;
        else if (o != 7)
            for (int p = 0; p < DMAX; p++)
                if ((o * 7 + p * 3 + b) % 5 < 3) w[p] = 1'b1;
        image_row = w;
    endfunction

    // ------------------------------------------------------------------
    // synthetic faults
    // ------------------------------------------------------------------
    int                      f_n     [N_FAULT];       // checks in the fault
    logic [INDEX_W-1:0]      f_chk   [N_FAULT][CPF];
    logic [POS_W-1:0]        f_pos   [N_FAULT][CPF];
    logic [CHECKS_BITS-1:0]  f_word  [N_FAULT];
    logic [POS_BITS-1:0]     f_pword [N_FAULT];
    logic [W-1:0]            f_mask  [N_FAULT];

    task automatic make_fault(input int i, input int n, input int k0, input int p0,
                              input int k1, input int p1, input int k2, input int p2);
        f_n[i] = n;
        f_chk[i][0] = INDEX_W'(k0); f_pos[i][0] = POS_W'(p0);
        f_chk[i][1] = INDEX_W'(k1); f_pos[i][1] = POS_W'(p1);
        f_chk[i][2] = INDEX_W'(k2); f_pos[i][2] = POS_W'(p2);
        f_word[i] = '0; f_pword[i] = '0; f_mask[i] = '0;
        for (int e = 0; e < n; e++) begin
            f_word[i][e * (1 + INDEX_W)] = 1'b1;
            f_word[i][e * (1 + INDEX_W) + 1 +: INDEX_W] = f_chk[i][e];
            f_pword[i][e * POS_W +: POS_W] = f_pos[i][e];
            f_mask[i][f_chk[i][e]] = 1'b1;
        end
    endtask

    localparam int T = N_FAULT - 1;   // scratch fault index used by the directed cases

    // n distinct banks: a random start bank, then step by one (bounded loop)
    task automatic make_faults();
        int n, b0, k;
        int ks [CPF], ps [CPF];
        make_fault(0, 1, 5, 2, 0, 0, 0, 0);            // one check (bank 1, offset 1)
        make_fault(1, 3, 0, 0, 9, 1, 18, 2);           // three banks (0, 1, 2)
        for (int i = 2; i < N_FAULT; i++) begin
            n  = 1 + int'(rnd() % 3);
            b0 = int'(rnd() % B);
            for (int e = 0; e < CPF; e++) begin ks[e] = 0; ps[e] = 0; end
            for (int e = 0; e < n; e++) begin
                k = int'(rnd() % D) * B + ((b0 + e) % B);   // offset random, bank distinct
                ks[e] = k; ps[e] = int'(rnd() % DMAX);
            end
            make_fault(i, n, ks[0], ps[0], ks[1], ps[1], ks[2], ps[2]);
        end
    endtask

    // ------------------------------------------------------------------
    // reference
    // ------------------------------------------------------------------
    logic [DMAX-1:0]   ref_avail [W];
    logic [VW_W-1:0]   ref_dp    [W];
    logic [SLOT_W-1:0] ref_owner [W];
    logic [W-1:0]      ref_ha, ref_owned;
    logic [SLOT_W-1:0] ref_slot  [W];   // the live slot owning check k

    // the row of slot c: every owned check whose slot number is c
    function automatic logic [W-1:0] ref_row(input int c);
        ref_row = '0;
        for (int k = 0; k < W; k++)
            if (ref_owned[k] && ref_slot[k] == SLOT_W'(c)) ref_row[k] = 1'b1;
    endfunction
    function automatic logic [W-1:0] dut_row(input int c);
        dut_row = '0;
        for (int k = 0; k < W; k++)
            if (dut.owned_checks_r[k] && dut.check_slot[k] == SLOT_W'(c)) dut_row[k] = 1'b1;
    endfunction
    logic [SLOT_W-1:0] ref_mi    [C];

    task automatic ref_walk();
        for (int k = 0; k < W; k++) begin
            ref_avail[k] = image_row(k % B, k / B); ref_dp[k] = INF; ref_owner[k] = '0;
            ref_ha[k] = (ref_avail[k] != '0); ref_owned[k] = 1'b0;
        end
        for (int c = 0; c < C; c++) ref_mi[c] = SLOT_W'(c);
    endtask

    task automatic ref_seed(input int k, input int s);
        ref_dp[k] = '0; ref_owner[k] = SLOT_W'(s); ref_owned[k] = 1'b1;
        ref_slot[k] = SLOT_W'(s);
    endtask

    task automatic ref_update(input int f, input logic [VW_W-1:0] vw, input int s,
                              input logic [C-1:0] partners);
        int k;
        for (int j = 0; j < W; j++)       // merge = relabel, on the state before this update
            if (ref_owned[j] && partners[ref_slot[j]]) ref_slot[j] = SLOT_W'(s);
        for (int e = 0; e < f_n[f]; e++) begin
            k = f_chk[f][e];
            ref_avail[k][f_pos[f][e]] = 1'b0;
            if (vw < ref_dp[k]) ref_dp[k] = vw;
            ref_owner[k] = SLOT_W'(s);
            ref_ha[k] = (ref_avail[k] != '0);
            ref_owned[k] = 1'b1;
            ref_slot[k] = SLOT_W'(s);
        end
        for (int c = 0; c < C; c++) if (partners[ref_mi[c]]) ref_mi[c] = SLOT_W'(s);
    endtask

    // expected lookup answer for fault f
    task automatic ref_lookup(input int f, output logic [B-1:0] v,
                              output logic [B-1:0][SLOT_W-1:0] sl);
        int k;
        v = '0; sl = '0;
        for (int e = 0; e < f_n[f]; e++) begin
            k = f_chk[f][e];
            v[k % B]  = ref_owned[k];
            sl[k % B] = ref_owned[k] ? ref_mi[ref_owner[k]] : '0;
        end
    endtask

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------
    task automatic mismatch(input string tag, input int idx, input int got,
                            input int exp, input string what);
        errors++;
        if (errors < 20) begin
            $display("  MISMATCH %s idx=%0d %s", tag, idx, what);
            $display("           got %0d exp %0d", got, exp);
        end
    endtask

    task automatic idle();
        rst = 0; shot_reset = 0; seed_valid = 0; upd_valid = 0;
    endtask

    // read sweeps advance time by #1 settles, so every edge-using operation first
    // returns to the "one unit after a posedge" phase
    task automatic align();
        @(posedge clk); #1;
    endtask

    task automatic drive_words(input int f);
        winner_checks = f_word[f]; winner_positions = f_pword[f];
    endtask

    // stored bank values by hierarchical name (constant generate index per arm)
    function automatic int bank_avail(input int b, input int o);
        bank_avail = 0;
        case (b)
            0: bank_avail = dut.g_bank[0].u_bank.u_available.mem[o];
            1: bank_avail = dut.g_bank[1].u_bank.u_available.mem[o];
            2: bank_avail = dut.g_bank[2].u_bank.u_available.mem[o];
            default: bank_avail = dut.g_bank[3].u_bank.u_available.mem[o];
        endcase
    endfunction
    function automatic int bank_dp(input int b, input int o);
        bank_dp = 0;
        case (b)
            0: bank_dp = dut.g_bank[0].u_bank.u_dp.mem[o];
            1: bank_dp = dut.g_bank[1].u_bank.u_dp.mem[o];
            2: bank_dp = dut.g_bank[2].u_bank.u_dp.mem[o];
            default: bank_dp = dut.g_bank[3].u_bank.u_dp.mem[o];
        endcase
    endfunction
    function automatic int bank_owner(input int b, input int o);
        bank_owner = 0;
        case (b)
            0: bank_owner = dut.g_bank[0].u_bank.u_owner.mem[o];
            1: bank_owner = dut.g_bank[1].u_bank.u_owner.mem[o];
            2: bank_owner = dut.g_bank[2].u_bank.u_owner.mem[o];
            default: bank_owner = dut.g_bank[3].u_bank.u_owner.mem[o];
        endcase
    endfunction

    // every stored value vs the reference
    task automatic check_tables(input string tag);
        int got, exp;
        for (int k = 0; k < W; k++) begin
            n_checks += 3;
            got = bank_avail(k % B, k / B); exp = ref_avail[k];
            if (got !== exp) mismatch(tag, k, got, exp, "available");
            got = bank_dp(k % B, k / B); exp = ref_dp[k];
            if (got !== exp) mismatch(tag, k, got, exp, "dp");
            got = bank_owner(k % B, k / B); exp = ref_owner[k];
            if (got !== exp) mismatch(tag, k, got, exp, "owner");
        end
        n_checks += 2;
        got = dut.has_available_r; exp = ref_ha;
        if (got !== exp) mismatch(tag, 0, got, exp, "has_available_r");
        got = dut.owned_checks_r; exp = ref_owned;
        if (got !== exp) mismatch(tag, 0, got, exp, "owned_checks_r");
        for (int c = 0; c < C; c++) begin
            n_checks += 2;
            got = dut_row(c); exp = ref_row(c);
            if (got !== exp) mismatch(tag, c, got, exp, "row");
            got = dut.merged_into[c]; exp = ref_mi[c];
            if (got !== exp) mismatch(tag, c, got, exp, "merged_into");
        end
    endtask

    // every read port vs the reference
    task automatic check_reads(input string tag);
        int got, exp;
        logic [SLOT_W-1:0] keep;
        for (int o = 0; o < D; o++) begin
            for (int b = 0; b < B; b++) rd_offset[b] = ADDR_W'(o);
            #1;
            for (int b = 0; b < B; b++) begin
                n_checks += 2;
                got = available_word[b]; exp = ref_avail[o * B + b];
                if (got !== exp) mismatch(tag, o * B + b, got, exp, "available_word");
                got = dp_word[b]; exp = ref_dp[o * B + b];
                if (got !== exp) mismatch(tag, o * B + b, got, exp, "dp_word");
            end
        end
        keep = slot;
        for (int c = 0; c < C; c++) begin
            slot = SLOT_W'(c);
            #1;
            n_checks++;
            got = cluster_row; exp = ref_row(c);
            if (got !== exp) mismatch(tag, c, got, exp, "cluster_row");
        end
        slot = keep;
        #1;
        n_checks += 2;
        got = has_available; exp = ref_ha;
        if (got !== exp) mismatch(tag, 0, got, exp, "has_available out");
        got = owned_checks; exp = ref_owned;
        if (got !== exp) mismatch(tag, 0, got, exp, "owned_checks out");
    endtask

    task automatic check_all(input string tag);
        check_tables(tag);
        check_reads(tag);
    endtask

    // lookup outputs for the words on the inputs
    task automatic check_lookup(input int f, input string tag);
        logic [B-1:0] v;
        logic [B-1:0][SLOT_W-1:0] sl;
        int got, exp;
        ref_lookup(f, v, sl);
        for (int b = 0; b < B; b++) begin
            n_checks += 2;
            got = owner_valid[b]; exp = v[b];
            if (got !== exp) mismatch(tag, b, got, exp, "owner_valid");
            got = owner_slot[b]; exp = sl[b];
            if (got !== exp) mismatch(tag, b, got, exp, "owner_slot");
        end
        n_checks++;
        got = winner_mask; exp = f_mask[f];
        if (got !== exp) mismatch(tag, f, got, exp, "winner_mask");
    endtask

    task automatic lookup(input int f, input string tag);
        drive_words(f);
        #1;
        check_lookup(f, tag);
    endtask

    // seed: one cycle, visible the next
    task automatic seed(input int k, input int s, input string tag);
        align();
        seed_valid = 1; seed_check = INDEX_W'(k); seed_slot = SLOT_W'(s);
        @(posedge clk); #1;
        idle();
        ref_seed(k, s);
        check_all(tag);
    endtask

    // update: words + command in T, captured at its end, applied in T+1, visible in T+2
    task automatic update(input int f, input logic [VW_W-1:0] vw, input int s,
                          input logic [C-1:0] partners, input string tag);
        align();
        drive_words(f);
        slot = SLOT_W'(s); upd_valid = 1; upd_vw = vw; upd_partners = partners;
        #1;
        check_lookup(f, {tag, " (lookup in T)"});
        @(posedge clk); #1;                       // end of T: captured
        idle();
        drive_words(3);                           // junk words in T+1
        #1;
        check_tables({tag, " (old in T+1)"});
        lookup(3, {tag, " (lookup in T+1 sees old)"});
        @(posedge clk); #1;                       // end of T+1: applied
        ref_update(f, vw, s, partners);
        check_all(tag);
    endtask

    // shot_reset: the walk, exactly D cycles busy
    task automatic walk(input string tag);
        align();
        shot_reset = 1;
        #1;
        n_checks++;
        if (!walk_busy) mismatch(tag, 0, walk_busy, 1, "busy in the start cycle");
        @(posedge clk); #1;
        idle();
        for (int i = 1; i < D; i++) begin
            n_checks++;
            if (!walk_busy) mismatch(tag, i, walk_busy, 1, "busy in cycle");
            @(posedge clk); #1;
        end
        n_checks++;
        if (walk_busy) mismatch(tag, D, walk_busy, 0, "not busy after D cycles");
        ref_walk();
        check_all(tag);
    endtask

    // ------------------------------------------------------------------
    // the run
    // ------------------------------------------------------------------
    int next_slot, s, f, p, kind;
    logic [DMAX-1:0] w;
    logic [C-1:0] partners;
    int live_n, live_s [C];
    int free_n, free_k [W];

    initial begin
        rnd_state = 32'h2026_1022;
        $display("tb_GrowTables: start");
        make_faults();
        $display("tb_GrowTables: faults built");
        idle();
        slot = '0; seed_check = '0; seed_slot = '0; upd_vw = '0; upd_partners = '0;
        for (int b = 0; b < B; b++) rd_offset[b] = '0;
        drive_words(2);

        // --- 1. rst alone restores everything ---
        rst = 1;
        @(posedge clk); #1;
        rst = 0;
        for (int i = 0; i < D; i++) begin
            n_checks++;
            if (!walk_busy) mismatch("after rst", i, walk_busy, 1, "busy in cycle");
            @(posedge clk); #1;
        end
        n_checks++;
        if (walk_busy) mismatch("after rst", D, walk_busy, 0, "not busy after D cycles");
        ref_walk();
        check_all("after rst");
        $display("tb_GrowTables: case 1 done");

        // --- 2. seed into slot 0 and look it up ---
        $display("tb_GrowTables: case %s", "2");
        seed(5, 0, "seed check 5 into slot 0");
        lookup(0, "lookup fault 0 after seed");
        n_checks++;
        if (!(owner_valid[1] && owner_slot[1] == 0))
            mismatch("slot 0 is a legal owner", 1, owner_slot[1], 0, "owner_slot");

        // --- 3. free updates on slot 0 ---
        $display("tb_GrowTables: case %s", "3");
        update(1, 20, 0, '0, "update fault 1 vw 20");
        update(1, 10, 0, '0, "update fault 1 vw 10");
        update(1, 15, 0, '0, "update fault 1 vw 15");
        n_checks++;
        if (!(bank_dp(0, 0) == 10 && bank_dp(1, 2) == 10 && bank_dp(2, 4) == 10))
            mismatch("dp keeps the minimum", 0, bank_dp(0, 0), 10, "dp");
        w = ref_avail[0];
        while (w != '0) begin
            p = 0;
            while (!w[p]) p++;
            make_fault(T, 1, 0, p, 0, 0, 0, 0);
            update(T, 50, 0, '0, "clear check 0 bit");
            w[p] = 1'b0;
        end
        n_checks++;
        if (ref_ha[0] || dut.has_available_r[0])
            mismatch("has_available[0] dropped", 0, dut.has_available_r[0], 0, "bit");
        for (int c = 0; c < C; c++) begin
            n_checks++;
            if (dut.merged_into[c] != c)
                mismatch("merged_into untouched", c, dut.merged_into[c], c, "merged_into");
        end

        // --- 4. merge chain ---
        $display("tb_GrowTables: case %s", "4");
        seed(14, 1, "seed check 14 into slot 1");    // bank 2, offset 3
        seed(23, 2, "seed check 23 into slot 2");    // bank 3, offset 5
        make_fault(T, 2, 5, 1, 14, 0, 0, 0);          // check 5 (owned by 0), check 14 (owned by 1)
        lookup(T, "lookup before merge 1 into 0");
        n_checks++;
        if (owner_slot[2] != 1) mismatch("check 14 owned by slot 1", 2, owner_slot[2], 1, "owner_slot");
        update(T, 7, 0, C'(1) << 1, "merge 1 into 0");
        n_checks += 2;
        if (dut.merged_into[1] != 0) mismatch("merged_into[1] = 0", 1, dut.merged_into[1], 0, "merged_into");
        if (!(dut.owned_checks_r[14] && dut.check_slot[14] == 0)) mismatch("row 0 holds row 1", 0, (dut.owned_checks_r[14] && dut.check_slot[14] == 0), 1, "bit 14");
        lookup(T, "lookup after merge 1 into 0");
        n_checks++;
        if (owner_slot[2] != 0) mismatch("stored owner 1 answers live slot 0", 2, owner_slot[2], 0, "owner_slot");

        make_fault(T, 2, 9, 3, 23, 2, 0, 0);          // check 9 (owned by 0), check 23 (own, slot 2)
        lookup(T, "lookup before merge 0 into 2");
        n_checks++;
        if (!(owner_slot[1] == 0 && owner_slot[3] == 2))
            mismatch("owners before merge 0 into 2", 1, owner_slot[1], 0, "owner_slot");
        update(T, 9, 2, C'(1) << 0, "merge 0 (with 1) into 2");
        n_checks += 2;
        if (!(dut.merged_into[0] == 2 && dut.merged_into[1] == 2))
            mismatch("merged_into 0 and 1 = 2", 0, dut.merged_into[0], 2, "merged_into");
        if (!((dut.owned_checks_r[14] && dut.check_slot[14] == 2) && (dut.owned_checks_r[5] && dut.check_slot[5] == 2) && (dut.owned_checks_r[23] && dut.check_slot[23] == 2)))
            mismatch("row 2 holds rows 0 and 1", 2, (dut.owned_checks_r[14] && dut.check_slot[14] == 2), 1, "bits");
        make_fault(T, 1, 14, 0, 0, 0, 0, 0);
        lookup(T, "lookup check 14 after the chain");
        n_checks++;
        if (owner_slot[2] != 2) mismatch("stored owner 1 answers live slot 2", 2, owner_slot[2], 2, "owner_slot");

        // --- 5. an unowned check, then absorbed ---
        $display("tb_GrowTables: case %s", "5");
        make_fault(T, 1, 12, 0, 0, 0, 0, 0);          // bank 0, offset 3
        lookup(T, "lookup unowned check 12");
        n_checks++;
        if (owner_valid[0] || owner_slot[0] != 0)
            mismatch("unowned check answers 0, 0", 0, owner_valid[0], 0, "owner_valid");
        update(T, 3, 2, '0, "absorb check 12 into slot 2");
        lookup(T, "lookup check 12 after absorb");
        n_checks++;
        if (!(owner_valid[0] && owner_slot[0] == 2))
            mismatch("check 12 now owned by 2", 0, owner_slot[0], 2, "owner_slot");

        // --- 6. shot_reset mid-shot ---
        $display("tb_GrowTables: case %s", "6");
        walk("shot_reset walk");

        // --- 7. random mix ---
        $display("tb_GrowTables: case %s", "7");
        next_slot = 0;
        for (int i = 0; i < 400; i++) begin
            kind = int'(rnd() % 20);
            if (kind == 0) begin
                walk("random walk");
                next_slot = 0;
            end else if (kind <= 4 && next_slot < C) begin
                free_n = 0;
                for (int k = 0; k < W; k++) if (!ref_owned[k]) begin free_k[free_n] = k; free_n++; end
                if (free_n != 0) begin
                    seed(free_k[rnd() % free_n], next_slot, "random seed");
                    next_slot++;
                end
            end else if (next_slot > 0) begin
                live_n = 0;
                for (int c = 0; c < next_slot; c++) if (ref_mi[c] == c) begin live_s[live_n] = c; live_n++; end
                s = live_s[rnd() % live_n];
                f = int'(rnd() % (N_FAULT - 1));      // never the scratch fault
                lookup(f, "random lookup");
                partners = '0;
                for (int b = 0; b < B; b++)
                    if (owner_valid[b] && owner_slot[b] != s) partners[owner_slot[b]] = 1'b1;
                update(f, VW_W'(rnd() % INF), s, partners, "random update");
            end
        end
        check_all("after random mix");

        $display("%0d checks, %0d errors", n_checks, errors);
        if (errors == 0) $display("PASS"); else $display("FAIL");
        $finish;
    end

endmodule
