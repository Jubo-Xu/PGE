// Scan.sv - the whole candidate scan of one grow step: m winners, in order.
// SystemC twin: emulator/include/pge/scan.hpp.
//
// step_start with the cluster's checks and has_available gives up to M
// winners, one per sweep, each the smallest (vw, fault) over the step's
// boundary with every earlier winner excluded (the golden model's selection).
// Inside: BANKS BankCandidates and ExclusionLists, BoundaryStepper, MinTree,
// RunningMin, FaultWords and the one state machine.  Sweep 1 issues in the
// step_start cycle; in a winner cycle the winner report, the exclusion add
// and the next sweep_start coincide (no gap).  winner_valid pulses once per
// sweep (winner_found low = nothing eligible); step_done comes with the M-th
// found winner or the first empty sweep.  The marker leaves every bank with
// the same latency; the tree takes bank 0's.
//
// Parameters:
//   BANKS, DEPTH            geometry; WIDTH = BANKS*DEPTH
//   DMAX, ENTRIES           available-word width, store depth per bank
//   N_FAULT, FID_W          fault count and id width
//   W_W, VW_W               number system (quantization_hardware.py)
//   M                       sweeps per step (bits_per_step)
//   SLOTS, INDEX_W, POS_W, INFO_W   the compiler's fault words
//   TREE_STAGES             MinTree pipelining
//   MEM_DIR                 prefix for the compiler's .mem files ("" = bare names)
`timescale 1ns / 1ps

module Scan #(
    parameter int BANKS       = 16,
    parameter int DEPTH       = 16,
    parameter int DMAX        = 35,
    parameter int ENTRIES     = 531,
    parameter int N_FAULT     = 2232,
    parameter int FID_W       = 12,
    parameter int W_W         = 16,
    parameter int VW_W        = 16,
    parameter int M           = 4,
    parameter int SLOTS       = 6,
    parameter int INDEX_W     = 8,
    parameter int POS_W       = 6,
    parameter int INFO_W      = 13,
    parameter int TREE_STAGES = 0,
    parameter     MEM_DIR     = "",
    parameter int WIDTH       = BANKS * DEPTH,
    parameter int OFF_W       = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter int BANK_BITS   = (BANKS <= 1) ? 1 : $clog2(BANKS),
    parameter int CHECKS_W    = SLOTS * (1 + INDEX_W),
    parameter int POSITIONS_W = SLOTS * POS_W,
    parameter int CNT_W       = $clog2(M + 1)
) (
    input  logic                        clk,
    input  logic                        rst,              // asynchronous, active high

    input  logic                        step_start,
    input  logic [WIDTH-1:0]            cluster_checks,
    input  logic [WIDTH-1:0]            has_available,

    // external per-bank tables, asynchronous, addressed by rd_offset
    output logic [BANKS-1:0][OFF_W-1:0] rd_offset,
    input  logic [BANKS-1:0][DMAX-1:0]  available_word,
    input  logic [BANKS-1:0][VW_W-1:0]  dp_word,

    // the winner stream
    output logic                        winner_valid,
    output logic                        winner_found,
    output logic [FID_W-1:0]            winner_fault,
    output logic [VW_W-1:0]             winner_vw,
    output logic [CHECKS_W-1:0]         winner_checks,
    output logic [POSITIONS_W-1:0]      winner_positions,
    output logic [INFO_W-1:0]           winner_info,
    output logic                        step_done,
    output logic                        busy
);

    // state machine
    typedef enum logic { S_IDLE = 1'b0, S_SWEEPING = 1'b1 } state_t;
    state_t           state;
    logic [CNT_W-1:0] found;             // winners found this step
    logic [WIDTH-1:0] boundary;          // latched for sweeps 2..M

    logic sweeping;
    assign sweeping = (state == S_SWEEPING);

    // stepper
    logic                        sweep_start;
    logic [WIDTH-1:0]            boundary_now;
    logic [BANKS-1:0]            issue_valid;
    logic [BANKS-1:0][OFF_W-1:0] issue_offset;
    logic                        last_issue, stepper_busy;

    assign boundary_now = step_start ? (cluster_checks & has_available) : boundary;

    BoundaryStepper #(.BANKS(BANKS), .DEPTH(DEPTH)) u_stepper (
        .clk(clk), .rst(rst), .sweep_start(sweep_start), .boundary_mask(boundary_now),
        .issue_valid(issue_valid), .issue_offset(issue_offset),
        .last_issue(last_issue), .busy(stepper_busy));

    // running minimum, fault words (their decode feeds the exclusion lists)
    logic             tree_valid, tree_last;
    logic [VW_W-1:0]  tree_vw;
    logic [FID_W-1:0] tree_fault;
    logic             fetch_valid, rm_winner_valid, rm_found;
    logic [FID_W-1:0] fetch_fault, rm_fault;
    logic [VW_W-1:0]  rm_vw;
    logic                   word_valid;
    logic [FID_W-1:0]       word_fault;
    logic [CHECKS_W-1:0]    word_checks;
    logic [POSITIONS_W-1:0] word_positions;
    logic [INFO_W-1:0]      word_info;

    // in the winner cycle: another sweep, or the step is done
    logic more, done_now, use_cache, excl_clear;
    assign more      = sweeping & rm_winner_valid & rm_found & (found + 1'b1 < CNT_W'(M));
    assign done_now  = sweeping & rm_winner_valid & ~more;
    assign sweep_start = step_start | more;
    // real table in sweep 1, cache from the first winner on
    assign use_cache  = ~step_start & ((found != '0) | (rm_winner_valid & rm_found));
    assign excl_clear = step_start;

    // decode the winner's fault word into per-bank exclusion adds (entry i =
    // {valid, index}, bank = low bits of index; at most one entry per bank)
    logic [BANKS-1:0]            add_valid;
    logic [BANKS-1:0][OFF_W-1:0] add_offset;
    logic [BANKS-1:0][POS_W-1:0] add_position;
    always_comb begin
        for (int b = 0; b < BANKS; b++) begin
            add_valid[b]    = 1'b0;
            add_offset[b]   = '0;
            add_position[b] = '0;
            for (int i = 0; i < SLOTS; i++) begin
                logic                slot_valid;
                logic [INDEX_W-1:0]  idx;
                slot_valid = word_checks[i * (1 + INDEX_W)];
                idx        = word_checks[i * (1 + INDEX_W) + 1 +: INDEX_W];
                if (more && slot_valid && idx[BANK_BITS-1:0] == BANK_BITS'(b)) begin
                    add_valid[b]    = 1'b1;
                    add_offset[b]   = OFF_W'(idx >> BANK_BITS);
                    add_position[b] = word_positions[i * POS_W +: POS_W];
                end
            end
        end
    end

    // banks and their exclusion lists
    logic [BANKS-1:0]            cand_valid, bank_last;
    logic [BANKS-1:0][VW_W-1:0]  cand_vw;
    logic [BANKS-1:0][FID_W-1:0] cand_fault;
    logic [BANKS-1:0][DMAX-1:0]  excl_word, bank_excluded;
    logic [BANKS-1:0]            excl_full;

    // "00".."99" for a bank number, with no $sformatf involved
    function automatic string bank2(input int v);
        bank2 = {string'(byte'(8'd48 + 8'(v / 10))), string'(byte'(8'd48 + 8'(v % 10)))};
    endfunction

    genvar b;
    generate
        for (b = 0; b < BANKS; b++) begin : g_bank
            // the lists still hold the previous step's entries in the step_start cycle
            assign bank_excluded[b] = step_start ? '0 : excl_word[b];

            BankCandidate #(
                .DEPTH(DEPTH), .DMAX(DMAX), .ENTRIES(ENTRIES), .FID_W(FID_W),
                .W_W(W_W), .VW_W(VW_W),
                // bank number via bank2(): XSim mangles $sformatf in a generate parameter
                .BASE_FILE  ({MEM_DIR, "base_bank",           bank2(b), ".mem"}),
                .FAULT_FILE ({MEM_DIR, "fault_id_store_bank", bank2(b), ".mem"}),
                .WEIGHT_FILE({MEM_DIR, "weight_store_bank",   bank2(b), ".mem"})
            ) u_bank (
                .clk(clk), .rst(rst),
                .in_valid(issue_valid[b]), .in_offset(issue_offset[b]),
                .in_last(last_issue), .use_cache(use_cache),
                .rd_offset(rd_offset[b]), .available_word(available_word[b]),
                .dp_word(dp_word[b]), .excluded_word(bank_excluded[b]),
                .cand_valid(cand_valid[b]), .cand_vw(cand_vw[b]),
                .cand_fault(cand_fault[b]), .out_last(bank_last[b]));

            ExclusionList #(.DEPTH(DEPTH), .DMAX(DMAX), .MAX_ENTRIES((M > 1) ? M - 1 : 1)) u_excl (
                .clk(clk), .rst(rst), .step_start(excl_clear),
                .add_valid(add_valid[b]), .add_offset(add_offset[b]),
                .add_position(add_position[b]),
                .q_offset(issue_offset[b]), .excluded_word(excl_word[b]),
                .full(excl_full[b]));
        end
    endgenerate

    // tree -> running minimum -> fault words
    MinTree #(.BANKS(BANKS), .STAGES(TREE_STAGES), .VW_W(VW_W), .FID_W(FID_W)) u_tree (
        .clk(clk), .rst(rst),
        .cand_valid(cand_valid), .cand_vw(cand_vw), .cand_fault(cand_fault),
        .in_last(bank_last[0]),
        .min_valid(tree_valid), .min_vw(tree_vw), .min_fault(tree_fault),
        .out_last(tree_last));

    RunningMin #(.VW_W(VW_W), .FID_W(FID_W)) u_rmin (
        .clk(clk), .rst(rst),
        .cand_valid(tree_valid), .cand_vw(tree_vw), .cand_fault(tree_fault),
        .in_last(tree_last),
        .fetch_valid(fetch_valid), .fetch_fault(fetch_fault),
        .winner_valid(rm_winner_valid), .winner_found(rm_found),
        .winner_vw(rm_vw), .winner_fault(rm_fault));

    FaultWords #(.N_FAULT(N_FAULT), .CHECKS_BITS(CHECKS_W), .POSITIONS_BITS(POSITIONS_W),
                 .INFO_BITS(INFO_W),
                 .CHECKS_FILE   ({MEM_DIR, "fault_to_checks.mem"}),
                 .POSITIONS_FILE({MEM_DIR, "fault_positions.mem"}),
                 .INFO_FILE     ({MEM_DIR, "fault_info.mem"})) u_words (
        .clk(clk), .rst(rst),
        .fetch_valid(fetch_valid), .fetch_fault(fetch_fault),
        .word_valid(word_valid), .word_fault(word_fault),
        .word_checks(word_checks), .word_positions(word_positions),
        .word_info(word_info));

    // outputs
    logic report;
    assign report           = sweeping & rm_winner_valid;
    assign winner_valid     = report;
    assign winner_found     = report & rm_found;
    assign winner_fault     = (report & rm_found) ? rm_fault        : '0;
    assign winner_vw        = (report & rm_found) ? rm_vw           : '0;
    assign winner_checks    = (report & rm_found) ? word_checks     : '0;
    assign winner_positions = (report & rm_found) ? word_positions  : '0;
    assign winner_info      = (report & rm_found) ? word_info       : '0;
    assign step_done        = done_now;
    assign busy             = sweeping | step_start;

    // the state machine
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state    <= S_IDLE;
            found    <= '0;
            boundary <= '0;
        end else begin
            unique case (state)
            S_IDLE: begin
                if (step_start) begin
                    boundary <= boundary_now;
                    found    <= '0;
                    state    <= S_SWEEPING;     // sweep 1 issued in this cycle
                end
            end
            S_SWEEPING: begin
                if (rm_winner_valid) begin
                    if (rm_found) found <= found + 1'b1;
                    if (done_now) state <= S_IDLE;
                    // otherwise the next sweep already started this cycle
                end
            end
            endcase
        end
    end

    // synthesis translate_off
    always_ff @(posedge clk or posedge rst) begin
        if (!rst) begin
            if (step_start && sweeping)
                $error("Scan: step_start while a step is in progress");
            for (int k = 1; k < BANKS; k++)
                if (bank_last[k] !== bank_last[0])
                    $error("Scan: marker out of step across banks");
            if (rm_winner_valid && rm_found && !word_valid)
                $error("Scan: winner reported without its fault words");
        end
    end
    // synthesis translate_on

endmodule
