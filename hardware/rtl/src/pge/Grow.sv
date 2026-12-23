// Grow.sv - the grow block: one seed or one grow step of one cluster.
// SystemC twin: emulator/include/pge/grow.hpp.
//
// Wires GrowTables (tables, lookup, update, walk), Scan (the m winners of a
// step), FaultCheck (per-winner decision), RREFInputFIFO and RREFEngine; owns
// no table, latches the start inputs, keeps the per-step registers and
// decides done.  seed and step are exclusive and refused while busy (inputs
// read in their own cycle only; paused / unpause_round are live).  shot_reset
// (driven from a register) starts the walk, resets the engine and clears the
// FIFO.  A seed takes one cycle, no done.  A step: Scan issues sweep 1 in the
// start cycle; every absorbed winner updates the tables and pushes a beat;
// done = the engine's out_valid if a beat was sent (2 cycles after its last
// accepted beat), else a register pulse the cycle after the last winner; the
// results (cluster_valid, n_logical = the global N_L, merged_clusters,
// pause_req / pause_round, stuck) are 0 except with done.  busy is low in the
// start cycle and high after; the next start or seed may come the cycle after
// done.  Simulation errors: start or seed while busy, start and seed in one
// cycle, shot_reset during a step.
//
// Memory files (MEM_DIR prefix, the compiler's bare names): Scan's
// base_bankNN / fault_id_store_bankNN / weight_store_bankNN / fault_to_checks /
// fault_positions / fault_info, GrowTables' available_bankNN / has_available.
`timescale 1ns / 1ps

module Grow #(
    parameter int WIDTH            = 256,
    parameter int BANKS            = 16,
    parameter int DMAX             = 35,
    parameter int ENTRIES          = 531,
    parameter int N_FAULT          = 2232,
    parameter int FID_W            = 12,
    parameter int W_W              = 16,
    parameter int VW_W             = 16,
    parameter int M                = 4,
    parameter int SLOT_W           = 6,
    parameter int CHECKS_PER_FAULT = 6,
    parameter int INDEX_W          = 8,
    parameter int POS_W            = 6,
    parameter int N_OBS            = 1,
    parameter int ROUND_W          = 8,
    parameter int TREE_STAGES      = 0,
    parameter int RREF_BANKS       = 16,
    parameter int RREF_DEPTH       = 16,
    parameter int STAGE2_STEPS     = 0,     // RREF classify steps per cycle; 0 = M
    parameter bit FIFO_BYPASS      = 1'b1,  // RREF input FIFO same-cycle pass-through
    parameter bit LATE_VERDICT     = 1'b0,  // RREF verdict one cycle after the pivots
    parameter     MEM_DIR          = "",
    parameter int DEPTH       = WIDTH / BANKS,
    parameter int OFF_W       = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter int C           = 1 << SLOT_W,
    parameter int INFO_W      = N_OBS + ROUND_W,
    parameter int CHECKS_W    = CHECKS_PER_FAULT * (1 + INDEX_W),
    parameter int POSITIONS_W = CHECKS_PER_FAULT * POS_W
) (
    input  logic clk,
    input  logic rst,                             // asynchronous, active high; starts a walk

    input  logic shot_reset,

    // seed
    input  logic               seed_valid,
    input  logic [INDEX_W-1:0] seed_check,
    input  logic [SLOT_W-1:0]  seed_slot,

    // step
    input  logic                     start,
    input  logic [SLOT_W-1:0]        start_slot,
    input  logic [ROUND_W-1:0]       current_round,
    input  logic [WIDTH-1:0]         syndrome,
    input  logic                     prev_cluster_valid,
    input  logic [C-1:0]             paused,
    input  logic [C-1:0][ROUND_W-1:0] unpause_round,

    // continuous
    output logic             busy,
    output logic [WIDTH-1:0] owned_checks,

    // result, valid with done only
    output logic               done,
    output logic               cluster_valid,
    output logic [31:0]        n_logical,
    output logic [C-1:0]       merged_clusters,
    output logic               pause_req,
    output logic [ROUND_W-1:0] pause_round,
    output logic               stuck
);

    // state machine and registers
    typedef enum logic [1:0] { S_IDLE, S_STEPPING, S_WAIT_RESULT } state_t;
    state_t state;

    logic [SLOT_W-1:0]  slot_r;
    logic [ROUND_W-1:0] round_r;
    logic [WIDTH-1:0]   syndrome_r;
    logic               prev_valid_r;
    logic               sent_a_beat, found_any, pause_req_r, done_no_beat;
    logic [C-1:0]       partners_r;
    logic [ROUND_W-1:0] pause_round_r;
    logic [31:0]        n_logical_r;

    // wires between the submodules (named by source.port)
    logic                          tables_walk_busy;
    logic [SLOT_W-1:0]             tables_slot;
    logic [WIDTH-1:0]              tables_cluster_row, tables_has_available, tables_owned_checks;
    logic [WIDTH-1:0]              tables_winner_mask;
    logic [CHECKS_PER_FAULT-1:0]             tables_owner_valid;   // per fault-word entry
    logic [CHECKS_PER_FAULT-1:0][SLOT_W-1:0] tables_owner_slot;
    logic [CHECKS_PER_FAULT:0][SLOT_W:0]     check_named, fifo_named;
    logic                          tables_upd_valid;
    logic [BANKS-1:0][OFF_W-1:0]   scan_rd_offset;
    logic [BANKS-1:0][DMAX-1:0]    tables_available_word;
    logic [BANKS-1:0][VW_W-1:0]    tables_dp_word;

    logic                   scan_winner_valid, scan_winner_found, scan_step_done, scan_busy;
    logic [FID_W-1:0]       scan_winner_fault;
    logic [VW_W-1:0]        scan_winner_vw;
    logic [CHECKS_W-1:0]    scan_winner_checks;
    logic [POSITIONS_W-1:0] scan_winner_positions;
    logic [INFO_W-1:0]      scan_winner_info;

    logic               check_future, check_absorb, check_pause_valid;
    logic [C-1:0]       check_partners, check_c_idx;
    logic [N_OBS-1:0]   check_l_bits;
    logic [ROUND_W-1:0] check_pause_round;

    logic             fifo_push, fifo_push_empty_last;
    logic             fifo_valid, fifo_last, fifo_empty;
    logic [WIDTH-1:0] fifo_M, fifo_s_new;
    logic [N_OBS-1:0] fifo_L_new;
    logic [C-1:0]     fifo_c_idx;
    logic [SLOT_W-1:0] fifo_slot;

    logic             engine_rst;
    logic             engine_out_valid, engine_cluster_valid, engine_update_finish;
    logic [31:0]      engine_n_logical;
    logic [C-1:0]     engine_c_idx;

    // submodules
    GrowTables #(.WIDTH(WIDTH), .BANKS(BANKS), .DMAX(DMAX), .VW_W(VW_W), .SLOT_W(SLOT_W), .C(C),
                 .CHECKS_PER_FAULT(CHECKS_PER_FAULT), .INDEX_W(INDEX_W), .POS_W(POS_W),
                 .MEM_DIR(MEM_DIR)) u_tables (
        .clk(clk), .rst(rst), .shot_reset(shot_reset), .walk_busy(tables_walk_busy),
        .rd_offset(scan_rd_offset), .available_word(tables_available_word), .dp_word(tables_dp_word),
        .slot(tables_slot), .cluster_row(tables_cluster_row),
        .has_available(tables_has_available), .owned_checks(tables_owned_checks),
        .seed_valid(seed_valid), .seed_check(seed_check), .seed_slot(seed_slot),
        .winner_checks(scan_winner_checks), .winner_positions(scan_winner_positions),
        .owner_valid(tables_owner_valid), .owner_slot(tables_owner_slot), .winner_mask(tables_winner_mask),
        .upd_valid(tables_upd_valid), .upd_vw(scan_winner_vw), .upd_named(check_named));

    Scan #(.BANKS(BANKS), .DEPTH(DEPTH), .DMAX(DMAX), .ENTRIES(ENTRIES), .N_FAULT(N_FAULT),
           .FID_W(FID_W), .W_W(W_W), .VW_W(VW_W), .M(M), .SLOTS(CHECKS_PER_FAULT),
           .INDEX_W(INDEX_W), .POS_W(POS_W), .INFO_W(INFO_W), .TREE_STAGES(TREE_STAGES),
           .MEM_DIR(MEM_DIR)) u_scan (
        .clk(clk), .rst(rst),
        .step_start(start), .cluster_checks(tables_cluster_row), .has_available(tables_has_available),
        .rd_offset(scan_rd_offset), .available_word(tables_available_word), .dp_word(tables_dp_word),
        .winner_valid(scan_winner_valid), .winner_found(scan_winner_found),
        .winner_fault(scan_winner_fault), .winner_vw(scan_winner_vw),
        .winner_checks(scan_winner_checks), .winner_positions(scan_winner_positions),
        .winner_info(scan_winner_info), .step_done(scan_step_done), .busy(scan_busy));

    FaultCheck #(.BANKS(CHECKS_PER_FAULT), .SLOT_W(SLOT_W), .C(C), .N_OBS(N_OBS), .ROUND_W(ROUND_W)) u_check (
        .winner_valid(scan_winner_valid), .winner_found(scan_winner_found), .winner_info(scan_winner_info),
        .owner_valid(tables_owner_valid), .owner_slot(tables_owner_slot),
        .slot(slot_r), .current_round(round_r), .paused(paused), .unpause_round(unpause_round),
        .future(check_future), .absorb(check_absorb), .partners(check_partners), .c_idx(check_c_idx), .named(check_named),
        .l_bits(check_l_bits), .pause_valid(check_pause_valid), .pause_round(check_pause_round));

    RREFInputFIFO #(.WIDTH(WIDTH), .N_OBS(N_OBS), .SLOT_W(SLOT_W), .C(C), .M(M),
                    .NAMED(CHECKS_PER_FAULT + 1), .BYPASS(FIFO_BYPASS)) u_fifo (
        .clk(clk), .rst(rst), .clear(shot_reset),
        .push(fifo_push), .push_mask(tables_winner_mask), .push_syndrome(syndrome_r),
        .push_l_bits(check_l_bits), .push_c_idx(check_c_idx), .push_named(check_named), .push_last(scan_step_done),
        .push_empty_last(fifo_push_empty_last), .push_slot(slot_r),
        .update_finish(engine_update_finish),
        .valid(fifo_valid), .last(fifo_last), .M_out(fifo_M), .s_new(fifo_s_new),
        .L_new(fifo_L_new), .c_idx(fifo_c_idx), .named(fifo_named), .slot(fifo_slot), .empty(fifo_empty));

    RREFEngine #(.BANKS(RREF_BANKS), .DEPTH(RREF_DEPTH), .M(M), .NCLUST(C), .NLOG(N_OBS),
                 .SLOT_W(SLOT_W), .NAMED(CHECKS_PER_FAULT + 1), .STAGE2_STEPS(STAGE2_STEPS),
                 .LATE_VERDICT(LATE_VERDICT)) u_engine (
        .clk(clk), .rst(engine_rst),
        .in_valid(fifo_valid), .in_last(fifo_last), .in_M(fifo_M), .in_c_idx(fifo_c_idx),
        .in_slot(fifo_slot), .in_named(fifo_named), .in_s_new(fifo_s_new), .in_L_new(fifo_L_new),
        .out_valid(engine_out_valid), .out_n_logical(engine_n_logical),
        .out_cluster_valid(engine_cluster_valid), .out_c_idx(engine_c_idx),
        .out_update_finish(engine_update_finish));

    // combinational
    assign tables_slot = start ? start_slot : slot_r;
    assign engine_rst  = rst | shot_reset;

    // this winner is absorbed: table update and beat
    logic absorbed;
    assign absorbed         = scan_winner_valid & check_absorb;
    assign tables_upd_valid = absorbed;
    assign fifo_push        = absorbed;
    // the step ends on a winner that sends no beat, after beats were sent
    assign fifo_push_empty_last = scan_winner_valid & scan_step_done & ~check_absorb & sent_a_beat;

    assign busy         = (state != S_IDLE) | tables_walk_busy;
    assign owned_checks = tables_owned_checks;

    // done: the engine's verdict if a beat was sent, else the register pulse
    assign done = ((state == S_WAIT_RESULT) & sent_a_beat & engine_out_valid) | done_no_beat;
    assign cluster_valid   = done & (sent_a_beat ? engine_cluster_valid : prev_valid_r);
    assign n_logical       = done ? (sent_a_beat ? engine_n_logical : n_logical_r) : '0;
    assign merged_clusters = done ? partners_r : '0;
    assign pause_req       = done & pause_req_r;
    assign pause_round     = (done & pause_req_r) ? pause_round_r : '0;
    assign stuck           = done & ~found_any & ~pause_req_r & ~prev_valid_r;

    // sequential
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state         <= S_IDLE;
            slot_r        <= '0;
            round_r       <= '0;
            syndrome_r    <= '0;
            prev_valid_r  <= 1'b0;
            sent_a_beat   <= 1'b0;
            found_any     <= 1'b0;
            pause_req_r   <= 1'b0;
            done_no_beat  <= 1'b0;
            partners_r    <= '0;
            pause_round_r <= '0;
            n_logical_r   <= '0;
        end else begin
            // the global N_L, held across steps; the engine's registers clear on shot_reset
            if (engine_out_valid) n_logical_r <= engine_n_logical;
            if (shot_reset)       n_logical_r <= '0;

            done_no_beat <= 1'b0;   // a one-cycle pulse

            unique case (state)
            S_IDLE: begin
                if (start) begin
                    slot_r        <= start_slot;
                    round_r       <= current_round;
                    syndrome_r    <= syndrome;
                    prev_valid_r  <= prev_cluster_valid;
                    sent_a_beat   <= 1'b0;
                    found_any     <= 1'b0;
                    pause_req_r   <= 1'b0;
                    partners_r    <= '0;
                    pause_round_r <= '0;
                    state         <= S_STEPPING;
                end
            end

            S_STEPPING: begin
                if (scan_winner_valid) begin
                    if (scan_winner_found) found_any <= 1'b1;
                    if (check_absorb) begin
                        sent_a_beat <= 1'b1;
                        partners_r  <= partners_r | check_partners;
                    end
                    if (check_pause_valid) begin
                        pause_req_r <= 1'b1;
                        if (check_pause_round > pause_round_r) pause_round_r <= check_pause_round;
                    end
                    if (scan_step_done) begin
                        state <= S_WAIT_RESULT;
                        if (!sent_a_beat && !check_absorb) done_no_beat <= 1'b1;
                    end
                end
            end

            S_WAIT_RESULT: begin
                if (done) state <= S_IDLE;
            end

            default: state <= S_IDLE;
            endcase
        end
    end

    // protocol checks (simulation only)
    // synthesis translate_off
    always_ff @(posedge clk or posedge rst) begin
        if (!rst) begin
            if ((start || seed_valid) && busy)
                $error("Grow: start or seed while busy");
            if (start && seed_valid)
                $error("Grow: start and seed in one cycle");
            if (shot_reset && state != S_IDLE)
                $error("Grow: shot_reset during a step");
        end
    end
    // synthesis translate_on

endmodule
