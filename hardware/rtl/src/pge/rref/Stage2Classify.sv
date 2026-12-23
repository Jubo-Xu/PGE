// Stage2Classify.sv - RREF transaction stage 2: classify, pivot, update state.
// SystemC twin: emulator/include/pge/rref/stage2_classify.hpp.
//
// Takes the M transformed columns from stage 1 and, per column j in order:
// cand = det_mask_final & b & M'[j]; cand == 0 is dependent (flip = OR_l
// (^(b_L[l] & M'[j]) ^ L_new[l][j]), N_L += flip, no pivot), else independent
// (pivot_bit = lowest bit of cand, row_mask = M'[j] ^ pivot_bit applied to the
// later columns and to s', b_L[l] |= pivot_bit where L_new[l][j], b &=
// ~pivot_bit).  Owns s', b (the pivot-free mask, resets to all ones), b_L and
// N_L; never touches M_T.  No det_mask masking is needed: pivot_bit and
// row_mask lie inside this cluster's rows (T is block-diagonal per cluster).
// The pivot isolate `cand & (~cand + 1)` is the longest path; LowestSetBitChunked
// is bit-identical (swap the two forms below and re-synthesise to compare).
//
// Timing: STEPS_PER_CYCLE steps per cycle, the first group from the inputs in
// the in_valid cycle, later groups from working registers; in_valid in cycle N
// gives out_valid in N + M / STEPS_PER_CYCLE, the pivots held until then; the
// state registers double as pipeline registers (one transaction in flight,
// in_valid while busy is a simulation error).  cluster_valid = (b & s' &
// det_mask) == 0 after the last group (LATE_VERDICT: one cycle later, from the
// registers).  Reset is synchronous and reaches state only.
`timescale 1ns / 1ps

module Stage2Classify #(
    parameter int WIDTH = 640,
    parameter int M     = 4,                     // columns per transaction
    parameter int NLOG  = 1,                     // L, observables
    parameter int STEPS_PER_CYCLE = M,           // steps per clock cycle; must divide M
    // 1: the verdict comes one cycle after out_valid, from the state registers
    parameter bit LATE_VERDICT = 1'b0
) (
    input  logic clk,
    input  logic rst,                            // synchronous, active high

    // from stage 1, valid for one cycle with in_valid
    input  logic                        in_valid,
    input  logic [M-1:0][WIDTH-1:0]     in_M_prime,
    input  logic [WIDTH-1:0]            in_det_mask_final,
    input  logic [WIDTH-1:0]            in_s_new,
    input  logic [M-1:0][NLOG-1:0]      in_L_new,

    // to stage 3, valid for one cycle with out_valid
    output logic                        out_valid,
    output logic [M-1:0][WIDTH-1:0]     out_pivot_bit,
    output logic [M-1:0][WIDTH-1:0]     out_pivot_mask,
    output logic [WIDTH-1:0]            out_det_mask_final,
    // some step found a pivot (valid with out_valid)
    output logic                        out_any_pivot,

    // the verdict; both hold after out_valid drops (RREFEngine gates them)
    output logic [31:0]                 out_n_logical,
    output logic                        out_cluster_valid,
    // the verdict is valid in this cycle: out_valid, or one cycle later
    output logic                        out_verdict_valid
);

    // state
    logic [WIDTH-1:0]            s_prime;
    logic [WIDTH-1:0]            b;             // PIVOT-FREE mask; resets to '1
    logic [NLOG-1:0][WIDTH-1:0]  b_L;
    logic [31:0]                 n_logical_errors;

    // the transaction in progress (STEPS_PER_CYCLE < M)
    localparam int G     = STEPS_PER_CYCLE;            // steps per group
    localparam int NG    = M / G;                      // groups = cycles per transaction
    localparam int GRP_W = (NG <= 1) ? 1 : $clog2(NG);

    logic [GRP_W-1:0]        grp;        // the group due this cycle; 0 = idle / first
    logic [M-1:0][WIDTH-1:0] work_col;   // columns still to do, next group at index 0
    logic [M-1:0][NLOG-1:0]  work_L;     // their L_new bits, shifted the same way
    logic                    busy, active, last_group;

    assign busy       = (NG > 1) && (grp != '0);
    assign active     = in_valid | busy;
    assign last_group = (NG <= 1) || (grp == GRP_W'(NG - 1));

    // this cycle's inputs: stage 1's outputs in the first cycle, else the registers
    logic [M-1:0][WIDTH-1:0] cur_col;
    logic [M-1:0][NLOG-1:0]  cur_L;
    logic [WIDTH-1:0]        cur_det;
    assign cur_col = busy ? work_col           : in_M_prime;
    assign cur_L   = busy ? work_L             : in_L_new;
    assign cur_det = busy ? out_det_mask_final : in_det_mask_final;

    // combinational chain: step j feeds step j+1
    // indexed [step], slot G = after the group's last step; unpacked by step
    // because the index is a genvar expression
    logic [WIDTH-1:0]           b_chain  [G+1];
    logic [WIDTH-1:0]           s_chain  [G+1];
    logic [NLOG-1:0][WIDTH-1:0] bL_chain [G+1];
    logic [31:0]                nl_chain [G+1];
    logic [M-1:0][WIDTH-1:0]    col_chain[G+1];

    logic [G-1:0][WIDTH-1:0] cand, pivot_bit, row_mask;
    logic [G-1:0]            independent, flip;
    logic [G-1:0][NLOG-1:0]  flip_per_obs;

    // one continuous assign per chain element: the procedural form is a
    // read-before-write in always_comb, which Verilator flags
    assign b_chain[0]  = b;
    assign s_chain[0]  = busy ? s_prime : (s_prime | in_s_new);   // the s' extension, once
    assign bL_chain[0] = b_L;
    assign nl_chain[0] = n_logical_errors;

    genvar step, obs, col;
    generate
        for (col = 0; col < M; col++) begin : g_seed
            assign col_chain[0][col] = cur_col[col];
        end

        for (step = 0; step < G; step++) begin : g_step

            assign cand[step] =
                cur_det & b_chain[step] & col_chain[step][step];
            assign independent[step] = |cand[step];

            // ---- pivot isolate: swap these two and re-synthesise ----
            // flat: one WIDTH-bit ripple
            assign pivot_bit[step] = cand[step] & (~cand[step] + 1);

            // segmented: CHUNK-bit ripples in parallel plus a short select
            // LowestSetBitChunked #(.WIDTH(WIDTH), .CHUNK(32))
            //     u_low (.vec(cand[step]), .low(pivot_bit[step]));

            assign row_mask[step] = col_chain[step][step] ^ pivot_bit[step];

            // dependent case: both terms set means no error (the parity is a
            // named intermediate, not an inline reduction next to a binary XOR)
            for (obs = 0; obs < NLOG; obs++) begin : g_flip
                logic [WIDTH-1:0] overlap;
                logic             parity;

                assign overlap = bL_chain[step][obs] & col_chain[step][step];
                assign parity  = ^overlap;
                assign flip_per_obs[step][obs] = parity ^ cur_L[step][obs];
            end
            assign flip[step] = |flip_per_obs[step];

            assign b_chain[step+1] = independent[step]
                                   ? (b_chain[step] & ~pivot_bit[step])
                                   : b_chain[step];

            assign s_chain[step+1] =
                (independent[step] && (s_chain[step] & pivot_bit[step]) != '0)
                ? (s_chain[step] ^ row_mask[step])
                : s_chain[step];

            for (obs = 0; obs < NLOG; obs++) begin : g_bL
                assign bL_chain[step+1][obs] =
                    (independent[step] && cur_L[step][obs])
                    ? (bL_chain[step][obs] | pivot_bit[step])
                    : bL_chain[step][obs];
            end

            assign nl_chain[step+1] = independent[step]
                                    ? nl_chain[step]
                                    : nl_chain[step] + 32'(flip[step]);

            // only later columns see this step's row operation (compile-time test)
            for (col = 0; col < M; col++) begin : g_col
                if (col > step) begin : g_later
                    assign col_chain[step+1][col] =
                        (independent[step] &&
                         (col_chain[step][col] & pivot_bit[step]) != '0)
                        ? (col_chain[step][col] ^ row_mask[step])
                        : col_chain[step][col];
                end else begin : g_earlier
                    assign col_chain[step+1][col] = col_chain[step][col];
                end
            end

        end
    endgenerate

    // cluster validity: every pivot-free row of this cluster has s' = 0, taken
    // from the end of the chain in the last group; the mask restricts the
    // global b / s' planes to this cluster
    logic cluster_valid_next;
    logic verdict_valid_r;
    assign out_verdict_valid = LATE_VERDICT ? verdict_valid_r : out_valid;
    assign cluster_valid_next =
        ((b_chain[G] & s_chain[G] & cur_det) == '0);

    // sequential
    always_ff @(posedge clk) begin
        if (rst) begin
            s_prime          <= '0;
            b                <= '1;        // every row starts PIVOT-FREE
            b_L              <= '0;
            n_logical_errors <= '0;
            grp              <= '0;
            out_valid        <= 1'b0;
            out_n_logical    <= '0;
            // a verdict, not state: there is none before any transaction
            out_cluster_valid <= 1'b0;
            verdict_valid_r   <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            // late verdict: from the registers, in the cycle the pivots are out
            verdict_valid_r <= out_valid;
            if (LATE_VERDICT && out_valid) begin
                out_n_logical     <= n_logical_errors;
                out_cluster_valid <= ((b & s_prime & out_det_mask_final) == '0);
            end
            if (active) begin
                s_prime          <= s_chain[G];
                b                <= b_chain[G];
                b_L              <= bL_chain[G];
                n_logical_errors <= nl_chain[G];

                if (last_group) begin
                    grp               <= '0;
                    if (!LATE_VERDICT) begin
                        out_n_logical     <= nl_chain[G];
                        out_cluster_valid <= cluster_valid_next;
                    end
                    out_valid         <= 1'b1;
                end else begin
                    grp <= grp + 1'b1;
                end
            end
        end
    end

    // outputs to stage 3: data outside the reset, read only with out_valid
    always_ff @(posedge clk) begin
        if (active) begin
            // this group's pivots, at their place in the transaction
            for (int j = 0; j < G; j++) begin
                out_pivot_bit [int'(grp) * G + j] <= independent[j] ? pivot_bit[j] : '0;
                out_pivot_mask[int'(grp) * G + j] <= independent[j] ? row_mask[j]  : '0;
            end
            if (!busy) out_det_mask_final <= in_det_mask_final;
            out_any_pivot <= (busy ? out_any_pivot : 1'b0) | (|independent);
        end
    end

    // the columns the group leaves, shifted so the next group starts at index 0
    generate
        if (NG > 1) begin : g_work
            always_ff @(posedge clk) begin
                if (active && !last_group) begin
                    for (int k = 0; k < M; k++) begin
                        work_col[k] <= (k + G < M) ? col_chain[G][(k + G) % M] : '0;
                        work_L[k]   <= (k + G < M) ? cur_L[(k + G) % M]        : '0;
                    end
                end
            end
        end else begin : g_no_work
            assign work_col = '0;
            assign work_L   = '0;
        end
    endgenerate

    // synthesis translate_off
    initial begin
        if (STEPS_PER_CYCLE < 1 || STEPS_PER_CYCLE > M || M % STEPS_PER_CYCLE != 0)
            $fatal(1, "Stage2Classify: STEPS_PER_CYCLE must divide M");
    end
    always_ff @(posedge clk) begin
        if (!rst && in_valid && busy)
            $error("Stage2Classify: in_valid while a transaction is still being classified");
    end
    // synthesis translate_on

endmodule
