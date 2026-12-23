// Stage3TSweep.sv - RREF transaction stage 3: the fused T update.
// SystemC twin: emulator/include/pge/rref/stage3_t_sweep.hpp.
//
// The only stage that writes M_T: for every column k in det_mask_final, v =
// M_T[k]; for j in 0..M-1: if (v & pivot_bit[j]) v ^= pivot_mask[j]; write v
// back.  One pass with one collect and one spread per column instead of M
// sweeps; no det_mask masking is needed (the pivots lie inside the cluster).
//
// Timing: the mask arrives one cycle before in_valid on pre_valid /
// pre_det_mask (stage 1's hand-over), so group 0's addresses are ready; from
// in_valid one group per cycle (<= one column per bank, BankAddrGen's
// next_mask is the residual), read-modify-write within the cycle, pivots from
// the inputs on arrival and from registers after.  update_finish is high
// (combinational) in the cycle the last write data is presented; a transaction
// without pivots finishes in its in_valid cycle, memory untouched.  The next
// transaction must not start before the cycle after update_finish.  Reset is
// synchronous and reaches state only.
`timescale 1ns / 1ps

module Stage3TSweep #(
    parameter int BANKS  = 16,
    parameter int DEPTH  = 40,
    parameter int M      = 4,                    // pivot/mask pairs
    parameter int WIDTH  = BANKS * DEPTH,
    parameter int ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
    input  logic clk,
    input  logic rst,                            // synchronous, active high

    // the transaction's mask, at least one cycle before in_valid; must equal
    // in_det_mask_final at in_valid (checked in simulation), never during a sweep
    input  logic                        pre_valid,
    input  logic [WIDTH-1:0]            pre_det_mask,

    // from stage 2, valid for one cycle with in_valid
    input  logic                        in_valid,
    input  logic                        in_any_pivot,   // some in_pivot_bit is set
    input  logic [M-1:0][WIDTH-1:0]     in_pivot_bit,
    input  logic [M-1:0][WIDTH-1:0]     in_pivot_mask,
    input  logic [WIDTH-1:0]            in_det_mask_final,

    // high for exactly the cycle the last write data is presented (combinational)
    output logic                        update_finish,

    // BankedRAM (asynchronous read)
    output logic [BANKS-1:0]             rd_en,
    output logic [BANKS-1:0][ADDR_W-1:0] rd_addr,
    input  logic [BANKS-1:0][WIDTH-1:0]  rd_data,
    output logic [BANKS-1:0]             wr_en,
    output logic [BANKS-1:0][ADDR_W-1:0] wr_addr,
    output logic [BANKS-1:0][WIDTH-1:0]  wr_data
);

    // state
    logic                        sweeping;       // groups remain after this cycle
    // columns not yet swept (this cycle's group included) and this cycle's
    // group, prepared one cycle ahead
    logic [WIDTH-1:0]             pending;
    logic [BANKS-1:0]             cur_en;
    logic [BANKS-1:0][ADDR_W-1:0] cur_addr;
    logic                         cur_last;
    logic [M-1:0][WIDTH-1:0]     pivot_bit, pivot_mask;

    // combinational: this cycle's group, read, update, write
    // pivots from the inputs on the arrival cycle, from the registers after
    logic [M-1:0][WIDTH-1:0] pivot_bit_now, pivot_mask_now;
    assign pivot_bit_now  = in_valid ? in_pivot_bit      : pivot_bit;
    assign pivot_mask_now = in_valid ? in_pivot_mask     : pivot_mask;

    // stage 2's any-pivot flag (saves an OR over M x WIDTH bits in front of the enables)
    logic any_pivot_in;
    assign any_pivot_in = in_any_pivot;

    logic active;
    assign active = in_valid ? any_pivot_in : sweeping;

    // the next group, prepared now: from the mask handed over early, or from
    // what this cycle's group leaves
    logic [BANKS-1:0]             strip_en_unused;
    logic [BANKS-1:0][ADDR_W-1:0] strip_addr_unused;
    logic [WIDTH-1:0]             after_cur;     // pending minus this cycle's group
    BankAddrGen #(.BANKS(BANKS), .DEPTH(DEPTH)) u_strip (
        .mask(pending), .en(strip_en_unused), .addr(strip_addr_unused),
        .next_mask(after_cur));

    logic [WIDTH-1:0]             nxt_mask;
    logic [BANKS-1:0]             nxt_en;
    logic [BANKS-1:0][ADDR_W-1:0] nxt_addr;
    logic [WIDTH-1:0]             nxt_rest;
    assign nxt_mask = pre_valid ? pre_det_mask : after_cur;
    BankAddrGen #(.BANKS(BANKS), .DEPTH(DEPTH)) u_agen (
        .mask(nxt_mask), .en(nxt_en), .addr(nxt_addr), .next_mask(nxt_rest));

    // covers[i][j]: mask i covers the position of pivot j (i < j)
    logic [M-1:0][M-1:0] covers;
    always_comb begin
        covers = '0;
        for (int i = 0; i < M; i++)
            for (int j = i + 1; j < M; j++)
                covers[i][j] = (pivot_mask_now[i] & pivot_bit_now[j]) != '0;
    end

    // The pivot chain per bank, read and written back in one cycle: pivot j
    // tests one bit, changed only by the earlier masks covering it, so all M
    // tests are collected from the column as read, corrected on M bits
    // (covers) and the selected masks applied in one XOR.
    genvar bank, step;
    generate
        for (bank = 0; bank < BANKS; bank++) begin : g_bank
            logic [M-1:0] raw;      // the column as read has pivot j's bit
            logic [M-1:0] hit;      // pivot j's mask is applied
            logic [WIDTH-1:0] flip;

            for (step = 0; step < M; step++) begin : g_step
                assign raw[step] = (rd_data[bank] & pivot_bit_now[step]) != '0;
            end

            always_comb begin
                hit  = '0;
                flip = '0;
                for (int j = 0; j < M; j++) begin
                    hit[j] = raw[j];
                    for (int i = 0; i < j; i++)
                        hit[j] = hit[j] ^ (hit[i] & covers[i][j]);
                end
                for (int j = 0; j < M; j++)
                    flip = flip ^ ({WIDTH{hit[j]}} & pivot_mask_now[j]);
            end

            assign rd_en[bank]   = active & cur_en[bank];
            assign rd_addr[bank] = cur_addr[bank];
            assign wr_en[bank]   = active & cur_en[bank];
            assign wr_addr[bank] = cur_addr[bank];
            assign wr_data[bank] = rd_data[bank] ^ flip;

    // synthesis translate_off
            // the step-by-step form this replaces
            logic [WIDTH-1:0] ref_v;
            always_comb begin
                ref_v = rd_data[bank];
                for (int j = 0; j < M; j++)
                    if ((ref_v & pivot_bit_now[j]) != '0) ref_v = ref_v ^ pivot_mask_now[j];
            end
            always_ff @(posedge clk)
                if (!rst && wr_en[bank] && wr_data[bank] !== ref_v)
                    $error("Stage3TSweep: bank %0d write differs from the step-by-step chain", bank);
    // synthesis translate_on
        end
    endgenerate

    // synthesis translate_off
    always_ff @(posedge clk)
        if (!rst) begin
            if (in_valid && any_pivot_in && pending !== in_det_mask_final)
                $error("Stage3TSweep: the mask handed over early differs from in_det_mask_final");
            if (in_valid && in_any_pivot != (in_pivot_bit != '0))
                $error("Stage3TSweep: in_any_pivot disagrees with the pivot bits");
            if (pre_valid && (in_valid || sweeping))
                $error("Stage3TSweep: pre_valid during a sweep");
        end
    // synthesis translate_off
    always_ff @(posedge clk)
        if (!rst && active)
            for (int j = 0; j < M; j++)
                if (!$onehot0(pivot_bit_now[j]))
                    $error("Stage3TSweep: pivot_bit %0d has more than one bit set", j);
    // synthesis translate_on

    // the last write data is presented now: no pivots on arrival, or the last group
    assign update_finish = (in_valid & ~any_pivot_in) | (active & cur_last);

    // sequential
    always_ff @(posedge clk) begin
        if (rst) begin
            sweeping   <= 1'b0;
        end else begin
            // groups remain if there are pivots and the residual is non-empty
            if (in_valid)      sweeping <= any_pivot_in && !cur_last;
            else if (sweeping) sweeping <= !cur_last;
        end
    end

    // data registers outside the reset: the group registers move on a
    // hand-over and after every group, the pivots are held from arrival
    always_ff @(posedge clk) begin
        if (pre_valid || active) begin
            pending  <= nxt_mask;
            cur_en   <= nxt_en;
            cur_addr <= nxt_addr;
            cur_last <= (nxt_rest == '0);
        end
        if (in_valid) begin
            pivot_bit  <= in_pivot_bit;
            pivot_mask <= in_pivot_mask;
        end
    end

endmodule
