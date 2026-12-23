// MinTree.sv - the scan's candidate reduction: BANKS candidates in, one out.
// SystemC twin: emulator/include/pge/min_tree.hpp.
//
// Picks the smallest (vw, fault id) pair, vw first and fault id on a tie (the
// golden model's key); an invalid input never wins, no valid input gives zero
// outputs and min_valid low.  LEVELS = log2(BANKS) two-input compares; STAGES
// registers (0 = combinational) give a latency of exactly STAGES cycles, the
// last register being the output.  in_last rides the same registers and comes
// out as out_last with the result of its cycle.  rst clears the registered
// valid bits and markers only.
//
// Parameters:
//   BANKS   candidate inputs (power of two)
//   STAGES  pipeline registers, 0..LEVELS
//   VW_W    virtual-weight width
//   FID_W   fault-id width
`timescale 1ns / 1ps

module MinTree #(
    parameter int BANKS  = 16,
    parameter int STAGES = 0,
    parameter int VW_W   = 16,
    parameter int FID_W  = 12,
    parameter int LEVELS = (BANKS > 1) ? $clog2(BANKS) : 0
) (
    input  logic clk,                            // used only when STAGES > 0
    input  logic rst,                            // asynchronous, active high

    input  logic [BANKS-1:0]            cand_valid,
    input  logic [BANKS-1:0][VW_W-1:0]  cand_vw,
    input  logic [BANKS-1:0][FID_W-1:0] cand_fault,
    input  logic                        in_last,

    output logic                        min_valid,
    output logic [VW_W-1:0]             min_vw,
    output logic [FID_W-1:0]            min_fault,
    output logic                        out_last
);

    // where the registers sit: REG_AFTER[l] = a register after l levels
    // levels spread evenly over STAGES segments (earlier segments take the
    // extra level); the last register follows all LEVELS levels
    function automatic logic [LEVELS:0] calc_reg_after();
        logic [LEVELS:0] m;
        int cum;
        m = '0;
        cum = 0;
        if (STAGES > 0)
            for (int s = 0; s < STAGES; s++) begin
                cum += LEVELS / STAGES + ((s < LEVELS % STAGES) ? 1 : 0);
                m[cum] = 1'b1;
            end
        return m;
    endfunction
    localparam logic [LEVELS:0] REG_AFTER = calc_reg_after();

    // synthesis translate_off
    initial begin
        if (BANKS < 1 || (BANKS & (BANKS - 1)) != 0)
            $error("MinTree: BANKS must be a power of two");
        if (STAGES < 0 || STAGES > LEVELS)
            $error("MinTree: STAGES must be in 0..LEVELS");
    end
    // synthesis translate_on

    // per-level values: *_c[l] = after l levels, before any register;
    //                   *_r[l] = the register after l levels (if any)
    // unpacked by level (indexed by genvar expressions), packed by bank;
    // level l uses entries 0 .. (BANKS >> l) - 1, the rest are tied to zero
    logic [BANKS-1:0]            v_c [LEVELS+1], v_r [LEVELS+1];
    logic [BANKS-1:0][VW_W-1:0]  w_c [LEVELS+1], w_r [LEVELS+1];
    logic [BANKS-1:0][FID_W-1:0] f_c [LEVELS+1], f_r [LEVELS+1];
    logic                        l_c [LEVELS+1], l_r [LEVELS+1];

    assign v_c[0] = cand_valid;
    assign w_c[0] = cand_vw;
    assign f_c[0] = cand_fault;
    assign l_c[0] = in_last;

    genvar l, i;
    generate
        for (l = 0; l < LEVELS; l++) begin : g_level
            // this level's input: the register after l levels if there is one
            logic [BANKS-1:0]            vi;
            logic [BANKS-1:0][VW_W-1:0]  wi;
            logic [BANKS-1:0][FID_W-1:0] fi;
            logic                        li;
            assign vi = REG_AFTER[l] ? v_r[l] : v_c[l];
            assign wi = REG_AFTER[l] ? w_r[l] : w_c[l];
            assign fi = REG_AFTER[l] ? f_r[l] : f_c[l];
            assign li = REG_AFTER[l] ? l_r[l] : l_c[l];

            for (i = 0; i < (BANKS >> (l + 1)); i++) begin : g_node
                // b wins iff a is invalid, or both valid and b's pair is smaller
                logic b_wins;
                assign b_wins = !vi[2*i] ||
                                (vi[2*i+1] &&
                                 (wi[2*i+1] < wi[2*i] ||
                                  (wi[2*i+1] == wi[2*i] && fi[2*i+1] < fi[2*i])));
                assign v_c[l+1][i] = vi[2*i] | vi[2*i+1];
                assign w_c[l+1][i] = b_wins ? wi[2*i+1] : wi[2*i];
                assign f_c[l+1][i] = b_wins ? fi[2*i+1] : fi[2*i];
            end
            for (i = (BANKS >> (l + 1)); i < BANKS; i++) begin : g_pad
                assign v_c[l+1][i] = 1'b0;
                assign w_c[l+1][i] = '0;
                assign f_c[l+1][i] = '0;
            end
            assign l_c[l+1] = li;
        end
    endgenerate

    // the registers: ONE block drives every level that has one
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            for (int k = 0; k <= LEVELS; k++) begin
                v_r[k] <= '0;
                l_r[k] <= 1'b0;
            end
        end else begin
            for (int k = 0; k <= LEVELS; k++)
                if (REG_AFTER[k]) begin
                    v_r[k] <= v_c[k];
                    w_r[k] <= w_c[k];
                    f_r[k] <= f_c[k];
                    l_r[k] <= l_c[k];
                end
        end
    end

    // outputs: the register after all LEVELS levels when pipelined
    localparam bit OUT_REG = (STAGES > 0);
    logic             ov;
    logic [VW_W-1:0]  ow;
    logic [FID_W-1:0] of;
    assign ov = OUT_REG ? v_r[LEVELS][0] : v_c[LEVELS][0];
    assign ow = OUT_REG ? w_r[LEVELS][0] : w_c[LEVELS][0];
    assign of = OUT_REG ? f_r[LEVELS][0] : f_c[LEVELS][0];

    assign min_valid = ov;
    assign min_vw    = ov ? ow : '0;
    assign min_fault = ov ? of : '0;
    assign out_last  = OUT_REG ? l_r[LEVELS] : l_c[LEVELS];

endmodule
