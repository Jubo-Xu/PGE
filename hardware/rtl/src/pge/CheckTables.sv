// CheckTables.sv - one bank's per-check tables: available bits, dp, owner.
// SystemC twin: emulator/include/pge/check_tables.hpp.
//
// Three distributed-RAM tables addressed by the bank-local offset: available
// [DEPTH] x DMAX (1 = unabsorbed position), dp [DEPTH] x VW_W (min vw over the
// absorbed adjacent faults), check_owner [DEPTH] x SLOT_W; plus the compiler's
// available image ROM.  Reads are asynchronous; owner validity is the top's
// owned_checks plane.  Writes land at the edge, one per cycle, mutually
// exclusive (simulation error otherwise): walk restores image / infinity / 0;
// update clears one available bit (upd_still_available = new word != 0),
// dp = min(dp, vw), owner = slot; seed sets dp = 0, owner = slot.  The
// read-modify-write uses port A's read-back, so an update is one cycle.  No
// reset: the walk (started by rst or shot_reset) gives the per-shot values.
//
// Parameters:
//   DEPTH, DMAX, VW_W, SLOT_W   as above
//   IMAGE_FILE                  available image, one DMAX-bit word per line
//   INIT_HEX                    0 = $readmemb, 1 = $readmemh
`timescale 1ns / 1ps

module CheckTables #(
    parameter int DEPTH      = 16,
    parameter int DMAX       = 35,
    parameter int VW_W       = 16,
    parameter int SLOT_W     = 6,
    parameter int ADDR_W     = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter int POS_W      = (DMAX  <= 1) ? 1 : $clog2(DMAX),
    parameter     IMAGE_FILE = "",
    parameter bit INIT_HEX   = 1'b0
) (
    input  logic              clk,

    // scan read (asynchronous)
    input  logic [ADDR_W-1:0] rd_offset,
    output logic [DMAX-1:0]   available_word,
    output logic [VW_W-1:0]   dp_word,

    // owner read (asynchronous)
    input  logic [ADDR_W-1:0] owner_offset,
    output logic [SLOT_W-1:0] owner_slot,

    // update: one absorbed winner's check in this bank
    input  logic              upd_valid,
    input  logic [ADDR_W-1:0] upd_offset,
    input  logic [POS_W-1:0]  upd_position,
    input  logic [VW_W-1:0]   upd_vw,
    input  logic [SLOT_W-1:0] upd_slot,
    output logic              upd_still_available,

    // seed
    input  logic              seed_valid,
    input  logic [ADDR_W-1:0] seed_offset,
    input  logic [SLOT_W-1:0] seed_slot,

    // reset walk
    input  logic              walk_valid,
    input  logic [ADDR_W-1:0] walk_offset
);

    // One write address for the three tables; the read-back follows it.
    logic [ADDR_W-1:0] wr_addr;
    assign wr_addr = walk_valid ? walk_offset
                   : upd_valid  ? upd_offset
                   : seed_valid ? seed_offset : '0;

    logic [DMAX-1:0]   avail_old, avail_new, avail_wr_data, image_word;
    logic [VW_W-1:0]   dp_old, dp_new;
    logic [SLOT_W-1:0] owner_old, owner_new;
    logic              avail_wr_en, dp_wr_en, owner_wr_en;

    // available: image on a walk, one bit cleared on an update
    assign avail_new     = avail_old & ~(DMAX'(1) << upd_position);
    assign avail_wr_en   = walk_valid | upd_valid;
    assign avail_wr_data = walk_valid ? image_word : avail_new;
    assign upd_still_available = upd_valid & (avail_new != '0);

    // dp: infinity on a walk, zero on a seed, min on an update
    assign dp_new   = walk_valid ? '1
                    : seed_valid ? '0
                    : ((upd_vw < dp_old) ? upd_vw : dp_old);
    assign dp_wr_en = walk_valid | upd_valid | seed_valid;

    // owner: cleared on a walk, the slot otherwise
    assign owner_new   = walk_valid ? '0 : upd_valid ? upd_slot : seed_slot;
    assign owner_wr_en = walk_valid | upd_valid | seed_valid;

    // the available table's address does not depend on the seed: this keeps
    // the top's seed pick off the upd_still_available path
    logic [ADDR_W-1:0] avail_addr;
    assign avail_addr = walk_valid ? walk_offset : upd_offset;

    RegFileRAM #(.DEPTH(DEPTH), .WIDTH(DMAX), .READ_PORTS(2)) u_available (
        .clk(clk), .wr_en(avail_wr_en), .wr_addr(avail_addr), .wr_data(avail_wr_data),
        .rd_data_a(avail_old), .rd_addr_b(rd_offset), .rd_data_b(available_word));

    RegFileRAM #(.DEPTH(DEPTH), .WIDTH(VW_W), .READ_PORTS(2)) u_dp (
        .clk(clk), .wr_en(dp_wr_en), .wr_addr(wr_addr), .wr_data(dp_new),
        .rd_data_a(dp_old), .rd_addr_b(rd_offset), .rd_data_b(dp_word));

    RegFileRAM #(.DEPTH(DEPTH), .WIDTH(SLOT_W), .READ_PORTS(2)) u_owner (
        .clk(clk), .wr_en(owner_wr_en), .wr_addr(wr_addr), .wr_data(owner_new),
        .rd_data_a(owner_old), .rd_addr_b(owner_offset), .rd_data_b(owner_slot));

    RegFileROM #(.DEPTH(DEPTH), .WIDTH(DMAX), .INIT_FILE(IMAGE_FILE),
                 .INIT_HEX(INIT_HEX)) u_image (
        .addr(walk_offset), .data(image_word));

    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (int'(walk_valid) + int'(upd_valid) + int'(seed_valid) > 1)
            $error("CheckTables: walk, update and seed must not be valid in the same cycle");
        if (upd_valid && int'(upd_position) >= DMAX)
            $error("CheckTables: update position out of range");
    end
    // synthesis translate_on

endmodule
