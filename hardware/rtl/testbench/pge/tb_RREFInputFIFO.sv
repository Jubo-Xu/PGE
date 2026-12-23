// tb_RREFInputFIFO.sv - self-checking testbench for RREFInputFIFO (mirror of
// emulator/tests/pge/test_rref_input_fifo.cpp).
//
// The tb plays the engine (drives update_finish) and keeps a reference queue of
// expected beats plus a waiting flag; every cycle drives, settles #1, compares
// valid / last / M_out / s_new / L_new / c_idx / empty, then clocks.  W=16 N_OBS=2
// SLOT_W=3 (C=8) M=4.  Cases as the C++ test (rst, bypass winner, stored beat
// after update_finish, empty last beat, full-buffer drain with a push mid-drain,
// 3-cycle spacing, 3000 random cycles).
`timescale 1ns / 1ps

module tb_RREFInputFIFO;

    localparam int W = 16, N_OBS = 2, SLOT_W = 3, C = 8, DEPTH = 4;

    logic clk;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic              rst, clear, push, push_last, push_empty_last, update_finish;
    logic [W-1:0]      push_mask, push_syndrome;
    logic [N_OBS-1:0]  push_l_bits;
    logic [C-1:0]      push_c_idx;
    logic [SLOT_W-1:0] push_slot;
    logic              valid, last, empty;
    logic [W-1:0]      M_out, s_new;
    logic [N_OBS-1:0]  L_new;
    logic [C-1:0]      c_idx;
    logic [C-1:0][SLOT_W:0] push_named, named;

    // the named list for a one-hot slot vector: one entry per set bit, {slot, valid}
    always_comb begin
        int n;
        n = 0;
        push_named = '0;
        for (int c = 0; c < C; c++)
            if (push_c_idx[c]) begin
                push_named[n] = {SLOT_W'(c), 1'b1};
                n++;
            end
    end

    // the one-hot slot vector a named list stands for
    function automatic logic [C-1:0] onehot_of_named();
        onehot_of_named = '0;
        for (int i = 0; i < C; i++)
            if (named[i][0]) onehot_of_named[named[i][SLOT_W:1]] = 1'b1;
    endfunction
    logic [SLOT_W-1:0] slot;

    RREFInputFIFO #(.WIDTH(W), .N_OBS(N_OBS), .SLOT_W(SLOT_W), .M(DEPTH)) dut (
        .clk(clk), .rst(rst), .clear(clear),
        .push(push), .push_mask(push_mask), .push_syndrome(push_syndrome),
        .push_l_bits(push_l_bits), .push_c_idx(push_c_idx), .push_named(push_named), .push_last(push_last),
        .push_empty_last(push_empty_last), .push_slot(push_slot),
        .update_finish(update_finish),
        .valid(valid), .last(last), .M_out(M_out), .s_new(s_new), .L_new(L_new), .c_idx(c_idx), .named(named), .slot(slot),
        .empty(empty));

    int n_checks = 0, n_fail = 0;
    task automatic chk(input bit c, input string what);
        n_checks++;
        if (!c) begin n_fail++; $display("  FAIL: %s", what); end
    endtask

    // ---- the reference queue (ring of 16, never holds more than DEPTH+1) ----
    localparam int QN = 16;
    logic [W-1:0]     q_M [QN], q_s [QN];
    logic [N_OBS-1:0] q_L [QN];
    logic [C-1:0]     q_c [QN];
    logic             q_last [QN];
    logic [SLOT_W-1:0] q_slot [QN];
    int q_head = 0, q_tail = 0, q_count = 0;
    logic ref_waiting = 1'b0;

    task automatic q_push(input logic [W-1:0] m, input logic [W-1:0] s, input logic [N_OBS-1:0] l,
                          input logic [C-1:0] ci, input logic lst, input logic [SLOT_W-1:0] sl);
        q_M[q_tail] = m; q_s[q_tail] = s; q_L[q_tail] = l; q_c[q_tail] = ci; q_last[q_tail] = lst;
        q_slot[q_tail] = sl;
        q_tail = (q_tail + 1) % QN; q_count++;
    endtask

    // ---- the drive of one cycle ----
    logic              d_push, d_empty_last, d_finish, d_last, d_clear;
    logic [W-1:0]      d_mask, d_syn;
    logic [N_OBS-1:0]  d_l;
    logic [C-1:0]      d_c;
    logic [SLOT_W-1:0] d_slot;

    task automatic clear_drive();
        d_push = 0; d_empty_last = 0; d_finish = 0; d_last = 0; d_clear = 0;
        d_mask = '0; d_syn = '0; d_l = '0; d_c = '0; d_slot = '0;
    endtask
    task automatic winner(input logic [W-1:0] m, input logic [W-1:0] s, input logic [N_OBS-1:0] l,
                          input logic [C-1:0] ci, input logic lst);
        clear_drive(); d_push = 1; d_mask = m; d_syn = s; d_l = l; d_c = ci; d_last = lst;
    endtask
    task automatic empty_last(input logic [SLOT_W-1:0] g);
        clear_drive(); d_empty_last = 1; d_slot = g;
    endtask
    task automatic finish();
        clear_drive(); d_finish = 1;
    endtask

    task automatic align();
        @(posedge clk); #1;
    endtask

    // one cycle: drive, compare with the reference, clock (ends aligned)
    task automatic cycle(input string what);
        logic exp_valid, was_empty;
        push = d_push; push_empty_last = d_empty_last; update_finish = d_finish; clear = d_clear;
        push_mask = d_mask; push_syndrome = d_syn; push_l_bits = d_l; push_c_idx = d_c;
        push_last = d_last; push_slot = d_slot;
        #1;
        was_empty = (q_count == 0);
        if (d_empty_last)      q_push('0, '0, '0, C'(1) << d_slot, 1'b1, d_slot);
        else if (d_push)       q_push(d_mask, d_mask & d_syn, d_l, d_c, d_last, d_slot);
        exp_valid = (q_count != 0) && !ref_waiting;
        chk(valid == exp_valid, {what, ": valid"});
        chk(empty == was_empty, {what, ": empty"});
        if (exp_valid) begin
            chk(onehot_of_named() == c_idx, {what, ": named lists the slots of c_idx"});
            chk(M_out == q_M[q_head] && s_new == q_s[q_head] && L_new == q_L[q_head] &&
                c_idx == q_c[q_head] && last == q_last[q_head], {what, ": beat"});
            chk(slot == q_slot[q_head], {what, ": slot"});
            if (!(M_out == q_M[q_head] && s_new == q_s[q_head] && L_new == q_L[q_head] &&
                  c_idx == q_c[q_head] && last == q_last[q_head]))
                $display("    got M %h s %h L %b c %b last %0d / exp M %h s %h L %b c %b last %0d",
                         M_out, s_new, L_new, c_idx, last,
                         q_M[q_head], q_s[q_head], q_L[q_head], q_c[q_head], q_last[q_head]);
            ref_waiting = q_last[q_head];
            q_head = (q_head + 1) % QN; q_count--;
        end else begin
            chk(M_out == '0 && s_new == '0 && L_new == '0 && c_idx == '0 && !last && slot == '0,
                {what, ": outputs 0 while not valid"});
        end
        if (d_finish) ref_waiting = 1'b0;
        if (d_clear) begin q_head = 0; q_tail = 0; q_count = 0; ref_waiting = 1'b0; end
        align();
    endtask

    task automatic idle(input int n, input string what);
        for (int i = 0; i < n; i++) begin clear_drive(); cycle($sformatf("%s idle %0d", what, i)); end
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

    int finish_in, stored_after_send;
    logic can_push;

    initial begin
        clear_drive();
        push = 0; push_empty_last = 0; update_finish = 0; push_last = 0; clear = 0;
        push_mask = '0; push_syndrome = '0; push_l_bits = '0; push_c_idx = '0; push_slot = '0;

        $display("case 1: rst");
        rst = 1'b1;
        align(); align();
        rst = 1'b0;
        #1;
        chk(!valid && empty && dut.count == 0 && !dut.waiting, "after rst");
        align();

        $display("case 2: bypass winner");
        winner(16'h0035, 16'hFF0F, 2'd2, 8'h08, 1'b0); cycle("bypass winner");
        chk(dut.count == 0 && !dut.waiting, "bypass: nothing stored, not waiting");
        idle(1, "after bypass");

        $display("case 3: last beat sets waiting");
        winner(16'h0040, 16'hFFFF, 2'd1, 8'h08, 1'b1); cycle("last beat");
        chk(dut.waiting && dut.count == 0, "last beat: waiting");
        winner(16'h0300, 16'h0100, 2'd3, 8'h0C, 1'b0); cycle("push while waiting");
        chk(dut.count == 1, "push while waiting: stored");
        idle(2, "waiting");
        finish(); cycle("update_finish cycle");
        chk(!dut.waiting && dut.count == 1, "after update_finish: free, entry kept");
        clear_drive(); cycle("cycle after update_finish");
        chk(dut.count == 0, "stored beat left");

        $display("case 4: empty last beat");
        empty_last(3'd5); cycle("empty last beat");
        chk(dut.waiting, "empty last: waiting");
        finish(); cycle("finish after empty last");
        idle(1, "after empty last");

        $display("case 5: in-order drain");
        winner(16'h0001, 16'hFFFF, 2'd0, 8'h01, 1'b1); cycle("drain: open a transaction");
        for (int i = 0; i < DEPTH; i++) begin
            winner(16'h0010 << i, 16'hFFFF, N_OBS'(i), 8'h02, i == DEPTH - 1);
            cycle($sformatf("drain: fill %0d", i));
        end
        chk(dut.count == DEPTH, "drain: full");
        finish(); cycle("drain: update_finish");
        winner(16'h8000, 16'hFFFF, 2'd1, 8'h04, 1'b0); cycle("drain: first leaves, a push goes behind");
        chk(dut.count == DEPTH, "drain: count unchanged on push + leave");
        clear_drive(); cycle("drain: second leaves");
        clear_drive(); cycle("drain: third leaves");
        clear_drive(); cycle("drain: fourth leaves (last)");
        chk(dut.waiting && dut.count == 1, "drain: waiting again, the late push still stored");
        finish(); cycle("drain: finish 2");
        clear_drive(); cycle("drain: the late push leaves");
        chk(dut.count == 0 && empty, "drain: empty");

        $display("case 6: a step at the 3-cycle spacing");
        for (int k = 0; k < DEPTH; k++) begin
            winner(16'h0007 << (2 * k), 16'h5555, N_OBS'(k), 8'h20, k == DEPTH - 1);
            cycle($sformatf("step: winner %0d", k));
            chk(dut.count == 0, "step: passed straight through");
            if (k != DEPTH - 1) idle(2, "step: gap");
        end
        chk(dut.waiting, "step: waiting after the last winner");
        idle(3, "step: sweep");
        finish(); cycle("step: finish");

        $display("case 7: clear while waiting with stored beats");
        winner(16'h0003, 16'hFFFF, 2'd1, 8'h02, 1'b1); cycle("clear: open a transaction");
        winner(16'h0030, 16'hFFFF, 2'd2, 8'h02, 1'b0); cycle("clear: stored beat 1");
        winner(16'h0300, 16'hFFFF, 2'd3, 8'h02, 1'b1); cycle("clear: stored beat 2");
        chk(dut.waiting && dut.count == 2, "clear: waiting with two stored");
        clear_drive(); d_clear = 1; cycle("clear cycle (behaves normally)");
        chk(!dut.waiting && dut.count == 0 && empty, "clear: empty, not waiting");
        winner(16'h0005, 16'hFFFF, 2'd0, 8'h04, 1'b0); cycle("clear: next winner bypasses");
        chk(dut.count == 0, "clear: bypassed");
        winner(16'h0050, 16'hFFFF, 2'd0, 8'h04, 1'b1); d_clear = 1; cycle("clear with a bypassed last beat");
        chk(!dut.waiting, "clear beats the waiting set by the same cycle's beat");

        $display("case 8: random");
        finish_in = -1;
        for (int t = 0; t < 3000; t++) begin
            clear_drive();
            stored_after_send = q_count - ((q_count != 0 && !ref_waiting) ? 1 : 0);
            can_push = (stored_after_send < DEPTH) || (q_count == 0 && !ref_waiting);
            if (ref_waiting) begin
                if (finish_in < 0) finish_in = int'(rnd() % 6);
                if (finish_in == 0) begin d_finish = 1; finish_in = -1; end
                else finish_in--;
            end
            if ((rnd() % 40) == 0) begin d_clear = 1; finish_in = -1; end
            if (can_push && (rnd() % 3) == 0) begin
                if ((rnd() % 5) == 0) begin d_empty_last = 1; d_slot = SLOT_W'(rnd()); end
                else begin
                    d_push = 1; d_mask = W'(rnd()); d_syn = W'(rnd());
                    d_l = N_OBS'(rnd()); d_c = 8'h01 | C'(rnd()); d_last = (rnd() % 4) == 0;
                    d_slot = SLOT_W'(rnd());   // every beat carries the slot
                end
            end
            cycle($sformatf("random %0d", t));
        end

        if (n_fail == 0) $display("PASS (%0d checks)", n_checks);
        else             $display("FAIL (%0d of %0d checks)", n_fail, n_checks);
        $finish;
    end

endmodule
