// BankCandidate.sv - one bank's scan datapath: a check in, a candidate out.
// SystemC twin: emulator/include/pge/bank_candidate.hpp.
//
// For the check issued at in_offset: eligible = available & ~excluded, its
// lowest set bit is the cheapest unabsorbed, unpicked fault (rows are sorted);
// fault id and weight are read at base + position from two block RAMs and
// vw = dp + weight (saturating, all-ones = +inf, quantization_hardware.py).
// dp comes from the external table in sweep 1 (use_cache low, copied into the
// cache) and from the cache in sweeps 2..m.  Latency 2: issue in cycle 0,
// outputs registered on the second edge; in_last comes out as out_last with
// that cycle's slot.  No candidate when in_valid is low or eligible is zero.
// rst clears the valid bits and markers in flight only.
//
// Parameters:
//   DEPTH, DMAX, ENTRIES, FID_W, W_W, VW_W   as the SystemC module
//   BASE_FILE, FAULT_FILE, WEIGHT_FILE       the compiler's per-bank .mem files
//   INIT_HEX                                 0 = $readmemb, 1 = $readmemh
`timescale 1ns / 1ps

module BankCandidate #(
    parameter int DEPTH   = 40,
    parameter int DMAX    = 35,
    parameter int ENTRIES = 560,
    parameter int FID_W   = 12,
    parameter int W_W     = 16,
    parameter int VW_W    = 16,
    parameter int OFF_W   = (DEPTH   <= 1) ? 1 : $clog2(DEPTH),
    parameter int ADDR_W  = (ENTRIES <= 1) ? 1 : $clog2(ENTRIES),
    parameter     BASE_FILE   = "",
    parameter     FAULT_FILE  = "",
    parameter     WEIGHT_FILE = "",
    parameter bit INIT_HEX    = 1'b0
) (
    input  logic              clk,
    input  logic              rst,              // asynchronous, active high

    // from the stepper / control
    input  logic              in_valid,
    input  logic [OFF_W-1:0]  in_offset,
    input  logic              in_last,
    input  logic              use_cache,

    // external asynchronous tables, addressed by rd_offset
    output logic [OFF_W-1:0]  rd_offset,
    input  logic [DMAX-1:0]   available_word,
    input  logic [VW_W-1:0]   dp_word,
    input  logic [DMAX-1:0]   excluded_word,

    // to the minimum tree
    output logic              cand_valid,
    output logic [VW_W-1:0]   cand_vw,
    output logic [FID_W-1:0]  cand_fault,
    output logic              out_last
);

    localparam logic [W_W-1:0]  W_INF  = '1;
    localparam logic [VW_W-1:0] VW_INF = '1;
    localparam logic [VW_W-1:0] VW_MAX = VW_INF - 1'b1;

    assign rd_offset = in_offset;

    // cycle 0: base, cache, eligible, position, store address
    logic [ADDR_W-1:0] base_addr;
    RegFileROM #(.DEPTH(DEPTH), .WIDTH(ADDR_W), .INIT_FILE(BASE_FILE),
                 .INIT_HEX(INIT_HEX)) u_base (
        .addr(in_offset), .data(base_addr));

    logic            cache_wr_en;
    logic [VW_W-1:0] cache_dp, cache_unused_b;
    assign cache_wr_en = in_valid & ~use_cache;
    RegFileRAM #(.DEPTH(DEPTH), .WIDTH(VW_W), .READ_PORTS(1)) u_cache (
        .clk(clk), .wr_en(cache_wr_en), .wr_addr(in_offset), .wr_data(dp_word),
        .rd_data_a(cache_dp), .rd_addr_b('0), .rd_data_b(cache_unused_b));

    logic [DMAX-1:0] eligible, elig_onehot;
    assign eligible = available_word & ~excluded_word;
    LowestSetBitChunked #(.WIDTH(DMAX), .CHUNK(32)) u_low (
        .vec(eligible), .low(elig_onehot));

    // one-hot -> position (at most one bit set)
    localparam int P_W = (DMAX <= 1) ? 1 : $clog2(DMAX);
    logic [P_W-1:0] pos;
    always_comb begin
        pos = '0;
        for (int k = 0; k < DMAX; k++)
            if (elig_onehot[k]) pos = P_W'(k);
    end

    logic              store_en;
    logic [ADDR_W-1:0] store_addr;
    assign store_en   = in_valid & (|eligible);
    assign store_addr = base_addr + ADDR_W'(pos);

    // the two stores (block RAM, one cycle)
    logic [FID_W-1:0] fault_data;
    logic [W_W-1:0]   weight_data;
    logic             fault_dv, weight_dv;
    SyncROM #(.DEPTH(ENTRIES), .WIDTH(FID_W), .INIT_FILE(FAULT_FILE),
              .INIT_HEX(INIT_HEX)) u_fault (
        .clk(clk), .en(store_en), .addr(store_addr),
        .data(fault_data), .data_valid(fault_dv));
    SyncROM #(.DEPTH(ENTRIES), .WIDTH(W_W), .INIT_FILE(WEIGHT_FILE),
              .INIT_HEX(INIT_HEX)) u_weight (
        .clk(clk), .en(store_en), .addr(store_addr),
        .data(weight_data), .data_valid(weight_dv));

    // cycle 0 -> 1 pipeline register, cycle 1 -> outputs
    logic            p_valid, p_last;
    logic [VW_W-1:0] p_dp;

    // widen + saturating add, combinational on the store data
    logic [VW_W-1:0] w_vw, vw;
    logic [VW_W:0]   sum;
    assign w_vw = (weight_data == W_INF) ? VW_INF : VW_W'(weight_data);
    assign sum  = {1'b0, p_dp} + {1'b0, w_vw};
    assign vw   = (p_dp == VW_INF || w_vw == VW_INF) ? VW_INF
                : (sum > {1'b0, VW_MAX})             ? VW_MAX
                :                                      sum[VW_W-1:0];

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            p_valid    <= 1'b0;
            p_dp       <= '0;
            p_last     <= 1'b0;
            cand_valid <= 1'b0;
            cand_vw    <= '0;
            cand_fault <= '0;
            out_last   <= 1'b0;
        end else begin
            // outputs from the store data of the read issued last edge
            cand_valid <= p_valid;
            cand_vw    <= p_valid ? vw         : '0;
            cand_fault <= p_valid ? fault_data : '0;
            out_last   <= p_last;
            // pipeline register
            p_valid <= store_en;
            p_dp    <= use_cache ? cache_dp : dp_word;
            p_last  <= in_last;
        end
    end

endmodule
