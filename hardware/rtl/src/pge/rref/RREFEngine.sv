// RREFEngine.sv - the whole RREF datapath: stages 1-3 plus the M_T store.
// SystemC twin: emulator/include/pge/rref/rref_engine.hpp.
//
// One transaction = one IncrementalRREFGlobal.add_columns() of the Python
// model: up to M faults, one per cycle, in_last on the final one; merge and
// absorption are the same transaction (in_c_idx is per fault).  No FSM: stage
// 1 out_valid -> stage 2 in_valid -> stage 2 out_valid -> stage 3.  Memory
// ownership is a mux: stage 1 by default, stage 3 from stage 2's out_valid
// (combinational: it reads in that cycle) through update_finish.  A mux, not
// an OR: stage 3's idle write data is not zero; synthesis folds the mux into
// an AND since stage 1 writes only DEPTH bits per bank.
//
// Two completion events: out_valid = the verdict (N_L, cluster validity, the
// merge set; zero when out_valid is low) at stage 2's verdict valid;
// out_update_finish = M_T committed, the next transaction may start the cycle
// after.  One transaction in flight (checked in simulation, no in_ready).
//
// Parameters:
//   BANKS, DEPTH   BankedRAM geometry; WIDTH = BANKS*DEPTH is the pi space
//   M              faults per transaction (bits_per_step)
//   NCLUST         C, the cluster-slot count
//   NLOG           L, the observable count
//   SLOT_W         width of a cluster slot number (in_slot)
//   STAGE2_STEPS   stage 2 classify steps per clock cycle (0 = M, one cycle);
//                  the verdict moves M / STAGE2_STEPS - 1 cycles later
// Reset is synchronous in the engine and its stages.
`timescale 1ns / 1ps

module RREFEngine #(
    parameter int BANKS  = 16,
    parameter int DEPTH  = 40,
    parameter int M      = 4,
    parameter int NCLUST = 70,
    parameter int NLOG   = 1,
    parameter int WIDTH  = BANKS * DEPTH,
    parameter int ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter int SLOT_W = (NCLUST <= 1) ? 1 : $clog2(NCLUST),
    parameter int NAMED  = NCLUST,           // entries of in_named
    parameter int STAGE2_STEPS = 0,          // classify steps per cycle; must divide M; 0 = M
    parameter bit LATE_VERDICT = 1'b0        // the verdict one cycle after the pivots (see stage 2)
) (
    input  logic clk,
    input  logic rst,                       // synchronous, active high

    // transaction stream: one fault per cycle, every input per-fault
    input  logic              in_valid,
    input  logic              in_last,      // final fault of this transaction
    input  logic [WIDTH-1:0]  in_M,         // this fault's checks
    input  logic [NCLUST-1:0] in_c_idx,     // clusters this fault touches
    input  logic [SLOT_W-1:0] in_slot,      // the slot that survives the merge
    input  logic [NAMED-1:0][SLOT_W:0] in_named,   // the slots of in_c_idx as a list
    input  logic [WIDTH-1:0]  in_s_new,     // syndrome bits it brings in
    input  logic [NLOG-1:0]   in_L_new,     // its logical effect

    // the verdict: one cycle, all presented together, ZERO otherwise
    output logic              out_valid,
    output logic [31:0]       out_n_logical,      // N_L, global for v1
    output logic              out_cluster_valid,  // (b & s' & det_mask) == 0
    output logic [NCLUST-1:0] out_c_idx,          // the merge set

    // separately: the sweep has committed and the engine is free
    output logic              out_update_finish
);

    // stage 1 -> stage 2
    logic                    stage1_out_valid;
    logic [M-1:0][WIDTH-1:0] stage1_out_M_prime;
    logic [WIDTH-1:0]        stage1_out_det_mask_final, stage1_out_s_new;
    logic [NCLUST-1:0]       stage1_out_c_idx;
    logic [M-1:0][NLOG-1:0]  stage1_out_L_new;

    // stage 2 -> stage 3, and the ungated verdict
    logic                    stage2_out_valid;
    logic [M-1:0][WIDTH-1:0] stage2_out_pivot_bit, stage2_out_pivot_mask;
    logic [WIDTH-1:0]        stage2_out_det_mask_final;
    logic [31:0]             stage2_out_n_logical;
    logic                    stage2_out_cluster_valid;
    logic                    stage2_verdict_valid;
    logic                    stage2_any_pivot;

    logic                    stage3_update_finish;

    // memory ports: one set per stage, plus what the store actually sees
    logic [BANKS-1:0]             stage1_rd_en, stage1_wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] stage1_rd_addr, stage1_wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  stage1_wr_data;

    logic [BANKS-1:0]             stage3_rd_en, stage3_wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] stage3_rd_addr, stage3_wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  stage3_wr_data;

    logic [BANKS-1:0]             store_rd_en, store_wr_en;
    logic [BANKS-1:0][ADDR_W-1:0] store_rd_addr, store_wr_addr;
    logic [BANKS-1:0][WIDTH-1:0]  store_wr_data, store_rd_data;

    // submodules
    Stage1MergeExtend #(.BANKS(BANKS), .DEPTH(DEPTH), .M(M),
                        .NCLUST(NCLUST), .NLOG(NLOG), .SLOT_W(SLOT_W),
                        .NAMED(NAMED)) stage1 (
        .clk, .rst,
        .in_valid, .in_last, .in_M, .in_c_idx, .in_slot, .in_named, .in_s_new, .in_L_new,
        .out_valid          (stage1_out_valid),
        .out_M_prime        (stage1_out_M_prime),
        .out_det_mask_final (stage1_out_det_mask_final),
        .out_s_new          (stage1_out_s_new),
        .out_c_idx          (stage1_out_c_idx),
        .out_L_new          (stage1_out_L_new),
        .rd_en   (stage1_rd_en),   .rd_addr (stage1_rd_addr),
        .rd_data (store_rd_data),
        .wr_en   (stage1_wr_en),   .wr_addr (stage1_wr_addr),
        .wr_data (stage1_wr_data));

    Stage2Classify #(.WIDTH(WIDTH), .M(M), .NLOG(NLOG),
                     .STEPS_PER_CYCLE(STAGE2_STEPS > 0 ? STAGE2_STEPS : M),
                     .LATE_VERDICT(LATE_VERDICT)) stage2 (
        .clk, .rst,
        .in_valid          (stage1_out_valid),
        .in_M_prime        (stage1_out_M_prime),
        .in_det_mask_final (stage1_out_det_mask_final),
        .in_s_new          (stage1_out_s_new),
        .in_L_new          (stage1_out_L_new),
        .out_valid          (stage2_out_valid),
        .out_pivot_bit      (stage2_out_pivot_bit),
        .out_pivot_mask     (stage2_out_pivot_mask),
        .out_det_mask_final (stage2_out_det_mask_final),
        .out_n_logical      (stage2_out_n_logical),
        .out_cluster_valid  (stage2_out_cluster_valid),
        .out_verdict_valid  (stage2_verdict_valid),
        .out_any_pivot      (stage2_any_pivot));

    Stage3TSweep #(.BANKS(BANKS), .DEPTH(DEPTH), .M(M)) stage3 (
        // stage 3 prepares its first group's addresses while stage 2 classifies
        .pre_valid         (stage1_out_valid),
        .pre_det_mask      (stage1_out_det_mask_final),
        .clk, .rst,
        .in_valid          (stage2_out_valid),
        .in_pivot_bit      (stage2_out_pivot_bit),
        .in_pivot_mask     (stage2_out_pivot_mask),
        .in_any_pivot      (stage2_any_pivot),
        .in_det_mask_final (stage2_out_det_mask_final),
        .update_finish     (stage3_update_finish),
        .rd_en   (stage3_rd_en),   .rd_addr (stage3_rd_addr),
        .rd_data (store_rd_data),
        .wr_en   (stage3_wr_en),   .wr_addr (stage3_wr_addr),
        .wr_data (stage3_wr_data));

    BankedRAM #(.BANKS(BANKS), .DEPTH(DEPTH), .WIDTH(WIDTH)) column_store (
        .clk,                                   // no reset: see BankedRAM.sv
        .rd_en   (store_rd_en),   .rd_addr (store_rd_addr),
        .rd_data (store_rd_data),
        .wr_en   (store_wr_en),   .wr_addr (store_wr_addr),
        .wr_data (store_wr_data));

    // memory ownership
    logic sweep_active;
    logic stage3_owns_memory;

    // the combinational term covers the cycle stage 3 issues its first read
    assign stage3_owns_memory = stage2_out_valid | sweep_active;

    // the clear wins: a one-group sweep or a no-pivot transaction starts and
    // finishes in the same cycle
    always_ff @(posedge clk) begin
        if (rst)                          sweep_active <= 1'b0;
        else if (stage3_update_finish)    sweep_active <= 1'b0;
        else if (stage2_out_valid)        sweep_active <= 1'b1;
    end

    // Stage 1 is the default owner; stage 3 takes the ports for its sweep.
    assign store_rd_en   = stage3_owns_memory ? stage3_rd_en   : stage1_rd_en;
    assign store_rd_addr = stage3_owns_memory ? stage3_rd_addr : stage1_rd_addr;
    assign store_wr_en   = stage3_owns_memory ? stage3_wr_en   : stage1_wr_en;
    assign store_wr_addr = stage3_owns_memory ? stage3_wr_addr : stage1_wr_addr;
    assign store_wr_data = stage3_owns_memory ? stage3_wr_data : stage1_wr_data;

    // outputs
    assign out_valid         = stage2_verdict_valid;
    assign out_n_logical     = stage2_verdict_valid ? stage2_out_n_logical : '0;
    assign out_cluster_valid = stage2_verdict_valid & stage2_out_cluster_valid;
    assign out_c_idx         = stage2_verdict_valid ? stage1_out_c_idx : '0;
    assign out_update_finish = stage3_update_finish;

    // protocol checks (simulation only)
    // synthesis translate_off
    // the mux hides a collision, so the stages' disjointness is checked here
    always_ff @(posedge clk) begin
        if (!rst) begin
            if ((|stage1_rd_en || |stage1_wr_en)
                && (|stage3_rd_en || |stage3_wr_en))
                $error("RREFEngine: stage 1 and stage 3 both driving the store");

            // one transaction in flight
            if (in_valid && sweep_active)
                $error("RREFEngine: transaction started while stage 3 sweeps");
        end
    end
    // synthesis translate_on

endmodule
