// RREFInputFIFO.sv - the RREF engine's input beats: assembly, buffer, send.
// SystemC twin: emulator/include/pge/rref_input_fifo.hpp.
//
// One absorbed winner = one beat {M = push_mask, s_new = push_syndrome &
// push_mask, L_new, c_idx, named, slot, last}; push_empty_last gives the beat
// {0, 0, 0, one-hot(push_slot), last = 1}.  A beat goes to the engine in the
// push cycle when BYPASS, the buffer is empty and the engine is free, else it
// is stored (depth M = one step's beats) and sent in order, one per cycle,
// whenever the engine is free.  waiting is set when a beat with last = 1 is
// sent, cleared by update_finish or clear.  Beat outputs are 0 unless valid.
// Simulation errors: push and push_empty_last in one cycle; a push into a
// full buffer with no entry leaving; update_finish while not waiting.
`timescale 1ns / 1ps

module RREFInputFIFO #(
    parameter int WIDTH  = 256,
    parameter int N_OBS  = 1,
    parameter int SLOT_W = 6,
    parameter int M      = 4,
    parameter int C      = 1 << SLOT_W,
    parameter int IDX_W  = (M <= 1) ? 1 : $clog2(M),
    parameter int CNT_W  = $clog2(M + 1),
    parameter int NAMED  = C,              // entries of the named list per beat
    // 1: same-cycle pass-through at an empty, free FIFO; 0: every beat is
    // stored first and reaches the engine one cycle later
    parameter bit BYPASS = 1'b1
) (
    input  logic clk,
    input  logic rst,                       // asynchronous, active high
    input  logic clear,                     // synchronous: same as rst for the buffer
                                            // and waiting (Grow's shot_reset; the
                                            // engine is reset with it, so no
                                            // update_finish is owed); the cycle
                                            // itself behaves normally

    // the winner's beat (winner cycle T)
    input  logic              push,         // FaultCheck.absorb
    input  logic [WIDTH-1:0]  push_mask,    // GrowTables.winner_mask
    input  logic [WIDTH-1:0]  push_syndrome,// Grow's latched syndrome
    input  logic [N_OBS-1:0]  push_l_bits,  // FaultCheck.l_bits
    input  logic [C-1:0]      push_c_idx,   // FaultCheck.c_idx
    input  logic [NAMED-1:0][SLOT_W:0] push_named,   // FaultCheck.named
    input  logic              push_last,    // this winner came with step_done

    // the empty last beat
    input  logic              push_empty_last,
    input  logic [SLOT_W-1:0] push_slot,    // Grow's latched slot (every beat carries it)

    // the engine
    input  logic              update_finish,// RREFEngine.out_update_finish
    output logic              valid,        // RREFEngine.in_valid
    output logic              last,         // RREFEngine.in_last
    output logic [WIDTH-1:0]  M_out,
    output logic [WIDTH-1:0]  s_new,
    output logic [N_OBS-1:0]  L_new,
    output logic [C-1:0]      c_idx,
    output logic [NAMED-1:0][SLOT_W:0] named,   // RREFEngine.in_named
    output logic [SLOT_W-1:0] slot,         // RREFEngine.in_slot: the slot that survives the merges

    output logic              empty         // count == 0
);

    // the buffer
    logic [WIDTH-1:0] buf_M     [M];
    logic [WIDTH-1:0] buf_s_new [M];
    logic [N_OBS-1:0] buf_L_new [M];
    logic [C-1:0]     buf_c_idx [M];
    logic [NAMED-1:0][SLOT_W:0] buf_named [M];
    logic [NAMED-1:0][SLOT_W:0] live_named;
    logic             buf_last  [M];
    logic [SLOT_W-1:0] buf_slot [M];
    logic [IDX_W-1:0] wr_idx, rd_idx;
    logic [CNT_W-1:0] count;
    logic             waiting;

    // the live beat
    logic [WIDTH-1:0] live_M, live_s_new;
    logic [N_OBS-1:0] live_L_new;
    logic [C-1:0]     live_c_idx;
    logic             live_last;
    logic [SLOT_W-1:0] live_slot;
    assign live_slot = (push | push_empty_last) ? push_slot : '0;
    always_comb begin
        live_M = '0; live_s_new = '0; live_L_new = '0; live_c_idx = '0; live_last = 1'b0;
        live_named = '0;
        if (push_empty_last) begin
            live_c_idx[push_slot] = 1'b1;
            live_named[NAMED-1]   = {push_slot, 1'b1};
            live_last = 1'b1;
        end else if (push) begin
            live_M     = push_mask;
            live_s_new = push_mask & push_syndrome;
            live_L_new = push_l_bits;
            live_c_idx = push_c_idx;
            live_named = push_named;
            live_last  = push_last;
        end
    end

    // the send rule
    logic arrive, bypass, send, store, leave;
    assign arrive = push | push_empty_last;
    assign bypass = BYPASS & arrive & (count == '0) & ~waiting;
    assign send   = bypass | ((count != '0) & ~waiting);
    assign store  = arrive & ~bypass;
    assign leave  = send & ~bypass;

    assign valid = send;
    assign last  = send & (bypass ? live_last : buf_last[rd_idx]);
    assign M_out = send ? (bypass ? live_M     : buf_M[rd_idx])     : '0;
    assign s_new = send ? (bypass ? live_s_new : buf_s_new[rd_idx]) : '0;
    assign L_new = send ? (bypass ? live_L_new : buf_L_new[rd_idx]) : '0;
    assign c_idx = send ? (bypass ? live_c_idx : buf_c_idx[rd_idx]) : '0;
    assign named = send ? (bypass ? live_named : buf_named[rd_idx]) : '0;
    assign slot  = send ? (bypass ? live_slot  : buf_slot[rd_idx])  : '0;
    assign empty = (count == '0);

    function automatic logic [IDX_W-1:0] next_idx(input logic [IDX_W-1:0] i);
        next_idx = (int'(i) + 1 == M) ? '0 : i + 1'b1;
    endfunction

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            wr_idx <= '0; rd_idx <= '0; count <= '0; waiting <= 1'b0;
        end else if (clear) begin
            wr_idx <= '0; rd_idx <= '0; count <= '0; waiting <= 1'b0;
        end else begin
            if (store) begin
                buf_M[wr_idx]     <= live_M;
                buf_s_new[wr_idx] <= live_s_new;
                buf_L_new[wr_idx] <= live_L_new;
                buf_c_idx[wr_idx] <= live_c_idx;
                buf_named[wr_idx] <= live_named;
                buf_last[wr_idx]  <= live_last;
                buf_slot[wr_idx]  <= live_slot;
                wr_idx <= next_idx(wr_idx);
            end
            if (leave) rd_idx <= next_idx(rd_idx);
            count <= count + CNT_W'(store) - CNT_W'(leave);
            if (update_finish) waiting <= 1'b0;
            if (send & last)   waiting <= 1'b1;
        end
    end

    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (push && push_empty_last)
            $error("RREFInputFIFO: push and push_empty_last in one cycle");
        if (store && !leave && int'(count) == M)
            $error("RREFInputFIFO: push into a full buffer");
        if (update_finish && !waiting)
            $error("RREFInputFIFO: update_finish while not waiting");
    end
    // synthesis translate_on

endmodule
