// BoundaryStepper.sv - the scan's source: walks a boundary mask bank by bank.
// SystemC twin: emulator/include/pge/boundary_stepper.hpp.
//
// Every cycle each bank gets the lowest remaining offset of the sweep's
// boundary (BankAddrGen) and those bits are cleared; last_issue flags the
// cycle of the final issue.  The first issue is in the sweep_start cycle
// itself (boundary_mask is read only then); an empty mask issues nothing but
// still pulses last_issue.  sweep_start while busy is a simulation error.
//
// Parameters:
//   BANKS, DEPTH   BankAddrGen geometry; WIDTH = BANKS * DEPTH
`timescale 1ns / 1ps

module BoundaryStepper #(
    parameter int BANKS  = 16,
    parameter int DEPTH  = 40,
    parameter int WIDTH  = BANKS * DEPTH,
    parameter int ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
    input  logic                         clk,
    input  logic                         rst,            // asynchronous, active high

    input  logic                         sweep_start,
    input  logic [WIDTH-1:0]             boundary_mask,  // read only while sweep_start

    output logic [BANKS-1:0]             issue_valid,
    output logic [BANKS-1:0][ADDR_W-1:0] issue_offset,
    output logic                         last_issue,
    output logic                         busy
);

    logic [WIDTH-1:0] remaining;
    logic             active;

    // The mask walked this cycle: the new boundary on a start, else what is
    // left of the current sweep, else nothing.
    logic             walking;
    logic [WIDTH-1:0] mask;
    assign walking = sweep_start | active;
    assign mask    = sweep_start ? boundary_mask : (active ? remaining : '0);

    logic [BANKS-1:0]             en;
    logic [BANKS-1:0][ADDR_W-1:0] addr;
    logic [WIDTH-1:0]             next_mask;
    BankAddrGen #(.BANKS(BANKS), .DEPTH(DEPTH)) u_gen (
        .mask(mask), .en(en), .addr(addr), .next_mask(next_mask));

    always_comb begin
        for (int b = 0; b < BANKS; b++) begin
            issue_valid[b]  = walking & en[b];
            issue_offset[b] = (walking & en[b]) ? addr[b] : '0;
        end
    end

    assign last_issue = walking & (next_mask == '0);
    assign busy       = walking;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            remaining <= '0;
            active    <= 1'b0;
        end else if (walking) begin
            remaining <= next_mask;
            active    <= ~last_issue;
        end
    end

    // synthesis translate_off
    always_ff @(posedge clk or posedge rst) begin
        if (!rst && sweep_start && active)
            $error("BoundaryStepper: sweep_start while a sweep is in progress");
    end
    // synthesis translate_on

endmodule
