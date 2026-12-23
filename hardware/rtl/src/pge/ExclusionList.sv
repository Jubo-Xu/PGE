// ExclusionList.sv - one bank's list of positions excluded this step.
// SystemC twin: emulator/include/pge/exclusion_list.hpp.
//
// Up to MAX_ENTRIES = m-1 entries of {offset, one-hot position}: the winners
// of the step's earlier sweeps, hidden from the later sweeps without writing
// the available table.  excluded_word = the OR of the entries matching
// q_offset, plus this cycle's add when add_offset == q_offset (the entry
// itself lands at the edge).  step_start and rst clear every entry.
//
// Parameters:
//   DEPTH        checks per bank (offset range)
//   DMAX         width of the one-hot (max check degree)
//   MAX_ENTRIES  m - 1
`timescale 1ns / 1ps

module ExclusionList #(
    parameter int DEPTH       = 40,
    parameter int DMAX        = 35,
    parameter int MAX_ENTRIES = 3,
    parameter int OFF_W       = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter int P_W         = (DMAX  <= 1) ? 1 : $clog2(DMAX),
    parameter int CNT_W       = $clog2(MAX_ENTRIES + 1)
) (
    input  logic             clk,
    input  logic             rst,            // asynchronous, active high

    input  logic             step_start,     // clear every entry

    input  logic             add_valid,      // record the winner's position in this bank
    input  logic [OFF_W-1:0] add_offset,
    input  logic [P_W-1:0]   add_position,

    input  logic [OFF_W-1:0] q_offset,       // the check being read this cycle
    output logic [DMAX-1:0]  excluded_word,  // combinational, bypass included

    output logic             full            // MAX_ENTRIES stored
);

    logic [MAX_ENTRIES-1:0]            valid;
    logic [MAX_ENTRIES-1:0][OFF_W-1:0] offset;
    logic [MAX_ENTRIES-1:0][DMAX-1:0]  onehot;
    logic [CNT_W-1:0]                  count;

    // the one decoder: position -> one-hot
    logic [DMAX-1:0] add_onehot;
    assign add_onehot = DMAX'(1) << add_position;

    // query: stored entries at q_offset, plus the bypass
    always_comb begin
        excluded_word = '0;
        for (int i = 0; i < MAX_ENTRIES; i++)
            if (valid[i] && offset[i] == q_offset)
                excluded_word = excluded_word | onehot[i];
        if (add_valid && add_offset == q_offset)
            excluded_word = excluded_word | add_onehot;
    end

    assign full = (count == CNT_W'(MAX_ENTRIES));

    // fill / clear
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            valid <= '0;
            count <= '0;
        end else if (step_start) begin
            valid <= '0;
            count <= '0;
        end else if (add_valid && !full) begin
            valid[count]  <= 1'b1;
            offset[count] <= add_offset;
            onehot[count] <= add_onehot;
            count         <= count + 1'b1;
        end
    end

    // synthesis translate_off
    always_ff @(posedge clk or posedge rst) begin
        if (!rst && !step_start && add_valid && full)
            $error("ExclusionList: add beyond MAX_ENTRIES");
    end
    // synthesis translate_on

endmodule
