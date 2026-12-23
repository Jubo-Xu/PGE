// FaultWords.sv - the three per-fault memories, read by the prefetch and held.
// SystemC twin: emulator/include/pge/fault_words.hpp.
//
// A request (fetch_valid, fetch_fault) in cycle T reads fault_to_checks,
// fault_positions and fault_info from three block RAMs; word_valid and the
// words are presented from T+1 on until the next request (the live ROM output
// in T+1, the holding register after).  Words pass through as the compiler
// packed them.  rst clears word_valid only.
`timescale 1ns / 1ps

module FaultWords #(
    parameter int N_FAULT        = 2232,
    parameter int CHECKS_BITS    = 54,
    parameter int POSITIONS_BITS = 36,
    parameter int INFO_BITS      = 13,
    parameter int FID_W          = (N_FAULT <= 1) ? 1 : $clog2(N_FAULT),
    parameter     CHECKS_FILE    = "",
    parameter     POSITIONS_FILE = "",
    parameter     INFO_FILE      = "",
    parameter bit INIT_HEX       = 1'b0
) (
    input  logic                      clk,
    input  logic                      rst,            // asynchronous, active high

    input  logic                      fetch_valid,
    input  logic [FID_W-1:0]          fetch_fault,

    output logic                      word_valid,
    output logic [FID_W-1:0]          word_fault,
    output logic [CHECKS_BITS-1:0]    word_checks,
    output logic [POSITIONS_BITS-1:0] word_positions,
    output logic [INFO_BITS-1:0]      word_info
);

    // three ROMs, one address and enable
    logic [CHECKS_BITS-1:0]    rom_checks;
    logic [POSITIONS_BITS-1:0] rom_positions;
    logic [INFO_BITS-1:0]      rom_info;
    logic                      rom_valid, rom_valid_p, rom_valid_i;

    SyncROM #(.DEPTH(N_FAULT), .WIDTH(CHECKS_BITS), .INIT_FILE(CHECKS_FILE),
              .INIT_HEX(INIT_HEX)) u_checks (
        .clk(clk), .en(fetch_valid), .addr(fetch_fault),
        .data(rom_checks), .data_valid(rom_valid));
    SyncROM #(.DEPTH(N_FAULT), .WIDTH(POSITIONS_BITS), .INIT_FILE(POSITIONS_FILE),
              .INIT_HEX(INIT_HEX)) u_positions (
        .clk(clk), .en(fetch_valid), .addr(fetch_fault),
        .data(rom_positions), .data_valid(rom_valid_p));
    SyncROM #(.DEPTH(N_FAULT), .WIDTH(INFO_BITS), .INIT_FILE(INFO_FILE),
              .INIT_HEX(INIT_HEX)) u_info (
        .clk(clk), .en(fetch_valid), .addr(fetch_fault),
        .data(rom_info), .data_valid(rom_valid_i));

    // holding register
    logic                      held_valid;
    logic [FID_W-1:0]          held_fault, pending_fault;
    logic [CHECKS_BITS-1:0]    held_checks;
    logic [POSITIONS_BITS-1:0] held_positions;
    logic [INFO_BITS-1:0]      held_info;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            held_valid     <= 1'b0;
            held_fault     <= '0;
            pending_fault  <= '0;
            held_checks    <= '0;
            held_positions <= '0;
            held_info      <= '0;
        end else begin
            // remember which fault the ROMs will answer for next cycle
            if (fetch_valid) pending_fault <= fetch_fault;
            // capture the live output
            if (rom_valid) begin
                held_valid     <= 1'b1;
                held_fault     <= pending_fault;
                held_checks    <= rom_checks;
                held_positions <= rom_positions;
                held_info      <= rom_info;
            end
        end
    end

    // present: live ROM data the cycle after a request, else the register
    assign word_valid     = rom_valid | held_valid;
    assign word_fault     = rom_valid ? pending_fault : (held_valid ? held_fault     : '0);
    assign word_checks    = rom_valid ? rom_checks    : (held_valid ? held_checks    : '0);
    assign word_positions = rom_valid ? rom_positions : (held_valid ? held_positions : '0);
    assign word_info      = rom_valid ? rom_info      : (held_valid ? held_info      : '0);

endmodule
