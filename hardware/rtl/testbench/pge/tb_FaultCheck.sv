// tb_FaultCheck.sv - self-checking testbench for FaultCheck (mirror of
// emulator/tests/pge/test_fault_check.cpp).
//
// Combinational: a reference function of the same inputs; every case drives,
// waits #1 and compares all seven outputs.  B=4 SLOT_W=3 (C=8) N_OBS=2 ROUND_W=4.
// Cases as the C++ test (valid / found low, own cluster only, foreign partners,
// future, ready, paused partners, slot 0 and C-1, 2000 random sets).
`timescale 1ns / 1ps

module tb_FaultCheck;

    localparam int B = 4, SLOT_W = 3, C = 8, N_OBS = 2, ROUND_W = 4;
    localparam int INFO_W = N_OBS + ROUND_W;

    logic              winner_valid, winner_found;
    logic [INFO_W-1:0] winner_info;
    logic [B-1:0]             owner_valid;
    logic [B-1:0][SLOT_W-1:0] owner_slot;
    logic [SLOT_W-1:0]        slot;
    logic [ROUND_W-1:0]       current_round;
    logic [C-1:0]             paused;
    logic [C-1:0][ROUND_W-1:0] unpause_round;
    logic               future, absorb, pause_valid;
    logic [C-1:0]       partners, c_idx;
    logic [B:0][SLOT_W:0] named;

    // the one-hot slot vector a named list stands for
    function automatic logic [C-1:0] onehot_of_named();
        onehot_of_named = '0;
        for (int i = 0; i < B + 1; i++)
            if (named[i][0]) onehot_of_named[named[i][SLOT_W:1]] = 1'b1;
    endfunction
    logic [N_OBS-1:0]   l_bits;
    logic [ROUND_W-1:0] pause_round;

    FaultCheck #(.BANKS(B), .SLOT_W(SLOT_W), .N_OBS(N_OBS), .ROUND_W(ROUND_W)) dut (
        .winner_valid(winner_valid), .winner_found(winner_found), .winner_info(winner_info),
        .owner_valid(owner_valid), .owner_slot(owner_slot),
        .slot(slot), .current_round(current_round),
        .paused(paused), .unpause_round(unpause_round),
        .future(future), .absorb(absorb), .partners(partners), .c_idx(c_idx), .named(named),
        .l_bits(l_bits), .pause_valid(pause_valid), .pause_round(pause_round));

    int n_checks = 0, n_fail = 0;
    task automatic chk(input bit c, input string what);
        n_checks++;
        if (!c) begin n_fail++; $display("  FAIL: %s", what); end
    endtask

    // ---- one input set (the driven values), one expected output set ----
    logic               i_valid, i_found;
    logic [N_OBS-1:0]   i_l;
    logic [ROUND_W-1:0] i_ready, i_round;
    logic [B-1:0]       i_ov;
    logic [SLOT_W-1:0]  i_os [B];
    logic [SLOT_W-1:0]  i_slot;
    logic [C-1:0]       i_paused;
    logic [ROUND_W-1:0] i_ur [C];

    logic               e_future, e_absorb, e_pv;
    logic [C-1:0]       e_partners, e_cidx;
    logic [N_OBS-1:0]   e_l;
    logic [ROUND_W-1:0] e_pr;

    task automatic reference();
        e_future = 0; e_absorb = 0; e_pv = 0; e_partners = '0; e_cidx = '0; e_l = '0; e_pr = '0;
        if (i_valid && i_found) begin
            if (i_ready > i_round) begin
                e_future = 1; e_pv = 1; e_pr = i_ready;
            end else begin
                e_absorb = 1; e_l = i_l;
                for (int b = 0; b < B; b++)
                    if (i_ov[b] && i_os[b] != i_slot) e_partners[i_os[b]] = 1'b1;
                e_cidx = e_partners; e_cidx[i_slot] = 1'b1;
                for (int c = 0; c < C; c++)
                    if (e_partners[c] && i_paused[c]) begin
                        e_pv = 1;
                        if (i_ur[c] > e_pr) e_pr = i_ur[c];
                    end
            end
        end
    endtask

    task automatic run(input string what);
        winner_valid = i_valid; winner_found = i_found;
        winner_info  = {i_ready, i_l};
        owner_valid  = i_ov;
        for (int b = 0; b < B; b++) owner_slot[b] = i_os[b];
        slot = i_slot; current_round = i_round; paused = i_paused;
        for (int c = 0; c < C; c++) unpause_round[c] = i_ur[c];
        #1;
        reference();
        chk(future == e_future && absorb == e_absorb && partners == e_partners &&
            c_idx == e_cidx && l_bits == e_l && pause_valid == e_pv && pause_round == e_pr, what);
        chk(onehot_of_named() == c_idx, {what, ": named lists the slots of c_idx"});
        if (!(future == e_future && absorb == e_absorb && partners == e_partners &&
              c_idx == e_cidx && l_bits == e_l && pause_valid == e_pv && pause_round == e_pr))
            $display("    future %0d/%0d absorb %0d/%0d partners %b/%b c_idx %b/%b l %b/%b pause %0d:%0d/%0d:%0d",
                     future, e_future, absorb, e_absorb, partners, e_partners, c_idx, e_cidx,
                     l_bits, e_l, pause_valid, pause_round, e_pv, e_pr);
    endtask

    // an absorbed winner on slot 3, round 2, with owners on banks 0..2
    task automatic base();
        i_valid = 1; i_found = 1; i_l = 2; i_ready = 1; i_slot = 3; i_round = 2;
        i_ov = 4'b0111;
        i_os[0] = 2; i_os[1] = 2; i_os[2] = 5; i_os[3] = 7;   // bank 3 unowned
        i_paused = '0;
        for (int c = 0; c < C; c++) i_ur[c] = 0;
    endtask

    // xorshift32
    logic [31:0] rng_state = 32'h2026_1023;
    function automatic logic [31:0] rnd();
        logic [31:0] x;
        x = rng_state;
        x = x ^ (x << 13); x = x ^ (x >> 17); x = x ^ (x << 5);
        rng_state = x;
        rnd = x;
    endfunction

    initial begin
        $display("case 1: valid low");
        base(); i_valid = 0; i_paused[2] = 1; i_ur[2] = 9; run("valid low: all outputs 0");
        chk(!absorb && !pause_valid && partners == '0 && c_idx == '0 && l_bits == '0 && pause_round == 0,
            "valid low: explicit zeros");

        $display("case 2: found low");
        base(); i_found = 0; run("found low: all outputs 0");
        chk(!absorb && c_idx == '0, "found low: explicit zeros");

        $display("case 3: own cluster only");
        base(); for (int b = 0; b < B; b++) i_os[b] = 3; run("own cluster only");
        chk(absorb && partners == '0 && c_idx == 8'b0000_1000 && l_bits == 2'b10, "own cluster only: explicit values");

        $display("case 4: foreign partners");
        base(); run("foreign partners {2,5}");
        chk(partners == 8'b0010_0100 && c_idx == 8'b0010_1100 && !pause_valid, "foreign partners: explicit values");

        $display("case 5: future");
        base(); i_ready = 3; i_paused[2] = 1; i_ur[2] = 9; run("future winner");
        chk(future && !absorb && pause_valid && pause_round == 3 && partners == '0 && c_idx == '0 && l_bits == '0,
            "future: pause_round = ready_round, nothing else");

        $display("case 6: ready == current");
        base(); i_ready = 2; run("ready == current is absorbed");
        chk(absorb && !future, "ready == current: explicit");

        $display("case 7: paused partners");
        base(); i_paused[2] = 1; i_ur[2] = 4; run("one paused partner");
        chk(pause_valid && pause_round == 4, "one paused partner: its round");
        base(); i_paused[2] = 1; i_ur[2] = 4; i_paused[5] = 1; i_ur[5] = 6; run("two paused partners");
        chk(pause_round == 6, "two paused: the max");
        base(); i_paused[6] = 1; i_ur[6] = 9; run("paused non-partner");
        chk(!pause_valid, "paused non-partner ignored");
        base(); i_paused[3] = 1; i_ur[3] = 9; run("paused own slot");
        chk(!pause_valid, "paused own slot ignored");

        $display("case 8: slot 0 and slot C-1");
        base(); i_slot = 0; i_os[1] = 0; run("slot 0");
        chk(c_idx == 8'b0010_0101, "slot 0: one-hot");
        base(); i_slot = C - 1; i_os[2] = C - 1; run("slot C-1");
        chk(c_idx == 8'b1000_0100, "slot C-1: one-hot");

        $display("case 9: random");
        for (int t = 0; t < 2000; t++) begin
            i_valid = (rnd() % 8) != 0; i_found = (rnd() % 8) != 0;
            i_l = N_OBS'(rnd()); i_ready = ROUND_W'(rnd());
            i_slot = SLOT_W'(rnd()); i_round = ROUND_W'(rnd());
            for (int b = 0; b < B; b++) begin i_ov[b] = rnd() % 2; i_os[b] = SLOT_W'(rnd()); end
            for (int c = 0; c < C; c++) begin i_paused[c] = (rnd() % 3) == 0; i_ur[c] = ROUND_W'(rnd()); end
            run($sformatf("random %0d", t));
        end

        if (n_fail == 0) $display("PASS (%0d checks)", n_checks);
        else             $display("FAIL (%0d of %0d checks)", n_fail, n_checks);
        $finish;
    end

endmodule
