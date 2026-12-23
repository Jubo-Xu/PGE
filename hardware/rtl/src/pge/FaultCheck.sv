// FaultCheck.sv - the per-winner decision of the grow block.
// SystemC twin: emulator/include/pge/fault_check.hpp.
//
// Combinational, evaluated in the winner cycle from Scan's winner, GrowTables'
// lookup of the same cycle and the step's latched context; every output is 0
// unless winner_valid.  winner_info = {ready_round, L bits}.  future = found
// and ready_round > current_round (the winner is dropped); absorb = found and
// not future.  With absorb: partners = the owner slots of the fault's checks
// other than slot, c_idx = partners | slot, named = the same as a list (entry
// BANKS = slot), l_bits = the L bits.  pause_valid / pause_round = ready_round
// for a future winner, else the max unpause_round over the paused partners
// (a paused partner is still merged).  BANKS here = entries per fault word.
`timescale 1ns / 1ps

module FaultCheck #(
    parameter int BANKS   = 16,
    parameter int SLOT_W  = 6,
    parameter int N_OBS   = 1,
    parameter int ROUND_W = 8,
    parameter int C       = 1 << SLOT_W,
    parameter int INFO_W  = N_OBS + ROUND_W,
    parameter int NAMED   = BANKS + 1
) (
    // Scan's winner
    input  logic              winner_valid,
    input  logic              winner_found,
    input  logic [INFO_W-1:0] winner_info,

    // GrowTables' lookup of the same cycle
    input  logic [BANKS-1:0]             owner_valid,
    input  logic [BANKS-1:0][SLOT_W-1:0] owner_slot,

    // the step's context
    input  logic [SLOT_W-1:0]        slot,
    input  logic [ROUND_W-1:0]       current_round,
    input  logic [C-1:0]             paused,
    input  logic [C-1:0][ROUND_W-1:0] unpause_round,

    // decision
    output logic               future,
    output logic               absorb,
    output logic [C-1:0]       partners,
    output logic [C-1:0]       c_idx,
    output logic [NAMED-1:0][SLOT_W:0] named,   // {slot, valid}
    output logic [N_OBS-1:0]   l_bits,
    output logic               pause_valid,
    output logic [ROUND_W-1:0] pause_round
);

    logic [ROUND_W-1:0] ready_round;
    logic               found, is_future;

    assign ready_round = winner_info[N_OBS +: ROUND_W];
    assign found       = winner_valid & winner_found;
    assign is_future   = found & (ready_round > current_round);

    assign future = is_future;
    assign absorb = found & ~is_future;

    // partners: one-hot of the partner slots
    always_comb begin
        partners = '0;
        for (int b = 0; b < BANKS; b++)
            if (absorb && owner_valid[b] && owner_slot[b] != slot)
                partners[owner_slot[b]] = 1'b1;
    end

    always_comb begin
        c_idx = partners;
        if (absorb) c_idx[slot] = 1'b1;
    end

    always_comb begin
        for (int b = 0; b < BANKS; b++)
            named[b] = (absorb && owner_valid[b] && owner_slot[b] != slot)
                       ? {owner_slot[b], 1'b1} : '0;
        named[BANKS] = absorb ? {slot, 1'b1} : '0;
    end

    assign l_bits = absorb ? winner_info[N_OBS-1:0] : '0;

    // pause round: one candidate per bank (the unpause round of its paused
    // partner, else 0) and a balanced maximum over the banks, depth log2(BANKS)
    logic [BANKS-1:0]              bank_paused;
    logic [BANKS-1:0][ROUND_W-1:0] bank_round;
    always_comb
        for (int b = 0; b < BANKS; b++) begin
            bank_paused[b] = absorb && owner_valid[b] && owner_slot[b] != slot
                             && paused[owner_slot[b]];
            bank_round[b]  = bank_paused[b] ? unpause_round[owner_slot[b]] : '0;
        end

    logic [ROUND_W-1:0] partner_round;
    always_comb begin
        logic [BANKS-1:0][ROUND_W-1:0] v;
        v = bank_round;
        for (int s = 1; s < BANKS; s *= 2)
            for (int i = 0; i + s < BANKS; i += 2 * s)
                if (v[i + s] > v[i]) v[i] = v[i + s];
        partner_round = v[0];
    end

    assign pause_valid = is_future | (|bank_paused);
    assign pause_round = is_future ? ready_round : partner_round;

endmodule
