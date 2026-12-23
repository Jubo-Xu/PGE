// GrowTables.sv - every table of the grow block, and every table write.
// SystemC twin: emulator/include/pge/grow_tables.hpp.
//
// Per bank: CheckTables (available, dp, check_owner RAM), restored by the
// ResetWalker at every shot (u_image = the compiler's has_available.mem).
// Global registers: has_available_r[W], owned_checks_r[W], check_slot[W] (the
// live slot owning each check; a cluster's row is {k : owned_checks_r[k] &&
// check_slot[k] == c}, merge = relabel, the row of a merged-away slot is
// empty) and merged_into[C].  Check index k = offset * BANKS + bank; a fault
// word holds CHECKS_PER_FAULT entries of {valid, index}, at most one per bank.
//
// Timing: walk = DEPTH cycles after rst / shot_reset (offset 0 loads the
// image, clears owned_checks, sets merged_into[c] = c); seed one cycle,
// visible the next; lookup combinational on winner_checks (owner_valid /
// owner_slot per entry, winner_mask); update issued in the winner cycle T,
// captured, applied in T+1, visible in T+2; reads combinational.
//
// Parameters:
//   WIDTH, BANKS, DMAX, VW_W, SLOT_W, CHECKS_PER_FAULT, INDEX_W, POS_W  as above
//   MEM_DIR    prefix for available_bankNN.mem and has_available.mem
//   INIT_HEX   0 = $readmemb, 1 = $readmemh
`timescale 1ns / 1ps

module GrowTables #(
    parameter int WIDTH            = 256,
    parameter int BANKS            = 16,
    parameter int DMAX             = 35,
    parameter int VW_W             = 16,
    parameter int SLOT_W           = 6,
    parameter int CHECKS_PER_FAULT = 6,
    parameter int INDEX_W          = 8,
    parameter int POS_W            = 6,
    parameter     MEM_DIR          = "",
    parameter bit INIT_HEX         = 1'b0,
    parameter int DEPTH       = WIDTH / BANKS,
    parameter int ADDR_W      = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter int BANK_W      = (BANKS <= 1) ? 1 : $clog2(BANKS),
    parameter int C           = 1 << SLOT_W,
    parameter int CHECKS_BITS = CHECKS_PER_FAULT * (1 + INDEX_W),
    parameter int POS_BITS    = CHECKS_PER_FAULT * POS_W
) (
    input  logic clk,
    input  logic rst,              // asynchronous, active high; starts a walk

    // walk
    input  logic shot_reset,
    output logic walk_busy,

    // scan reads (asynchronous)
    input  logic [BANKS-1:0][ADDR_W-1:0] rd_offset,
    output logic [BANKS-1:0][DMAX-1:0]   available_word,
    output logic [BANKS-1:0][VW_W-1:0]   dp_word,

    // the cluster being grown: cluster_row read target and update target
    input  logic [SLOT_W-1:0] slot,
    output logic [WIDTH-1:0]  cluster_row,
    output logic [WIDTH-1:0]  has_available,
    output logic [WIDTH-1:0]  owned_checks,

    // seed
    input  logic               seed_valid,
    input  logic [INDEX_W-1:0] seed_check,
    input  logic [SLOT_W-1:0]  seed_slot,

    // lookup (asynchronous) on the winner's words
    input  logic [CHECKS_BITS-1:0]       winner_checks,
    input  logic [POS_BITS-1:0]          winner_positions,
    // per fault-word entry: the check of entry i is owned, and by which live slot
    output logic [CHECKS_PER_FAULT-1:0]             owner_valid,
    output logic [CHECKS_PER_FAULT-1:0][SLOT_W-1:0] owner_slot,
    output logic [WIDTH-1:0]             winner_mask,

    // update of the winner on winner_checks / winner_positions
    input  logic            upd_valid,
    input  logic [VW_W-1:0] upd_vw,
    // FaultCheck.named: the partner slots and the grown slot
    input  logic [CHECKS_PER_FAULT:0][SLOT_W:0] upd_named
);

    // the per-bank split of a fault word
    typedef struct packed {
        logic [BANKS-1:0]             has_check;
        logic [BANKS-1:0][ADDR_W-1:0] offset;
        logic [BANKS-1:0][POS_W-1:0]  position;
        logic [WIDTH-1:0]             mask;
        logic [CHECKS_PER_FAULT-1:0]             entry_ok;     // entry i is its bank's check
        logic [CHECKS_PER_FAULT-1:0][BANK_W-1:0] entry_bank;
        logic [CHECKS_PER_FAULT-1:0][INDEX_W-1:0] entry_index;
    } split_t;

    function automatic split_t split(input logic [CHECKS_BITS-1:0] checks,
                                     input logic [POS_BITS-1:0]    positions);
        split_t             s;
        logic [INDEX_W-1:0] index;
        logic [BANK_W-1:0]  bk;
        s = '0;
        for (int i = 0; i < CHECKS_PER_FAULT; i++) begin
            if (checks[i * (1 + INDEX_W)]) begin                       // valid bit
                index = checks[i * (1 + INDEX_W) + 1 +: INDEX_W];
                bk    = index[BANK_W-1:0];
                if (!s.has_check[bk]) begin
                    s.has_check[bk] = 1'b1;
                    s.offset[bk]    = index[INDEX_W-1:BANK_W];
                    s.position[bk]  = positions[i * POS_W +: POS_W];
                    s.mask[index]   = 1'b1;
                    s.entry_ok[i]    = 1'b1;
                    s.entry_bank[i]  = bk;
                    s.entry_index[i] = index;
                end
            end
        end
        split = s;
    endfunction

    // registers
    logic [WIDTH-1:0]           has_available_r, owned_checks_r;
    logic [WIDTH-1:0][SLOT_W-1:0] check_slot;
    logic [C-1:0][SLOT_W-1:0]   merged_into;

    // the update register
    logic                   u_valid;
    logic [CHECKS_BITS-1:0] u_checks;
    logic [POS_BITS-1:0]    u_positions;
    logic [VW_W-1:0]        u_vw;
    logic [CHECKS_PER_FAULT:0][SLOT_W:0] u_named;
    logic [SLOT_W-1:0]      u_slot;

    // walker and image
    logic              walk_valid, walk_done, walk_first;
    logic [ADDR_W-1:0] walk_offset;
    logic [WIDTH-1:0]  image_word;

    ResetWalker #(.DEPTH(DEPTH)) u_walker (
        .clk(clk), .rst(rst), .start(shot_reset),
        .wr_valid(walk_valid), .wr_offset(walk_offset), .busy(walk_busy), .done(walk_done));

    RegFileROM #(.DEPTH(1), .WIDTH(WIDTH), .INIT_FILE({MEM_DIR, "has_available.mem"}),
                 .INIT_HEX(INIT_HEX)) u_image (.addr(1'b0), .data(image_word));

    assign walk_first = walk_valid & (walk_offset == '0);

    // the two splits: live words for the lookup, captured words for the update
    split_t live, cap;
    assign live = split(winner_checks, winner_positions);
    assign cap  = split(u_checks, u_positions);
    assign winner_mask = live.mask;

    // banks
    logic [BANKS-1:0]             bank_still_available;
    logic [BANKS-1:0][SLOT_W-1:0] bank_owner_slot;

    // "00".."99" for a bank number, with no $sformatf involved (XSim)
    function automatic string bank2(input int v);
        bank2 = {string'(byte'(8'd48 + 8'(v / 10))), string'(byte'(8'd48 + 8'(v % 10)))};
    endfunction

    genvar b;
    generate
        for (b = 0; b < BANKS; b++) begin : g_bank
            CheckTables #(
                .DEPTH(DEPTH), .DMAX(DMAX), .VW_W(VW_W), .SLOT_W(SLOT_W),
                .IMAGE_FILE({MEM_DIR, "available_bank", bank2(b), ".mem"}),
                .INIT_HEX(INIT_HEX)
            ) u_bank (
                .clk(clk),
                .rd_offset(rd_offset[b]), .available_word(available_word[b]), .dp_word(dp_word[b]),
                .owner_offset(live.offset[b]), .owner_slot(bank_owner_slot[b]),
                .upd_valid(u_valid & cap.has_check[b]), .upd_offset(cap.offset[b]),
                .upd_position(cap.position[b]), .upd_vw(u_vw), .upd_slot(u_slot),
                .upd_still_available(bank_still_available[b]),
                .seed_valid(seed_valid & (seed_check[BANK_W-1:0] == BANK_W'(b))),
                .seed_offset(seed_check[INDEX_W-1:BANK_W]), .seed_slot(seed_slot),
                .walk_valid(walk_valid), .walk_offset(walk_offset));
        end
    endgenerate

    // lookup per fault-word entry: check_slot is relabelled at every merge, so
    // it needs no translation through merged_into (checked below)
    always_comb
        for (int i = 0; i < CHECKS_PER_FAULT; i++) begin
            owner_valid[i] = live.entry_ok[i] && owned_checks_r[live.entry_index[i]];
            owner_slot[i]  = owner_valid[i] ? check_slot[live.entry_index[i]] : '0;
        end

    // synthesis translate_off
    always_ff @(posedge clk or posedge rst)
        if (!rst)
            for (int i = 0; i < CHECKS_PER_FAULT; i++)
                if (owner_valid[i] && owner_slot[i] !== merged_into[bank_owner_slot[live.entry_bank[i]]])
                    $error("GrowTables: entry %0d: check_slot %0d differs from the owner RAM via merged_into %0d",
                           i, owner_slot[i], merged_into[bank_owner_slot[live.entry_bank[i]]]);
    // synthesis translate_on

    // is slot number s one of the update's named slots (a few compares)
    function automatic logic is_named(input logic [SLOT_W-1:0] s);
        is_named = 1'b0;
        for (int i = 0; i <= CHECKS_PER_FAULT; i++)
            if (u_named[i][0] && u_named[i][SLOT_W:1] == s) is_named = 1'b1;
    endfunction

    // reads
    always_comb
        for (int k = 0; k < WIDTH; k++)
            cluster_row[k] = owned_checks_r[k] && (check_slot[k] == slot);
    assign has_available = has_available_r;
    assign owned_checks  = owned_checks_r;

    // merge = relabel: every owned check whose slot is a partner
    logic [WIDTH-1:0] relabel;
    always_comb
        for (int k = 0; k < WIDTH; k++)
            relabel[k] = owned_checks_r[k] && is_named(check_slot[k]);

    // check_slot writes (no reset: owned_checks_r gates every use)
    always_ff @(posedge clk) begin
        if (u_valid)
            for (int k = 0; k < WIDTH; k++)
                if (cap.mask[k] || relabel[k]) check_slot[k] <= u_slot;
        if (seed_valid) check_slot[seed_check] <= seed_slot;
    end

    // register writes
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            has_available_r <= '0;
            owned_checks_r  <= '0;
            for (int c = 0; c < C; c++) merged_into[c] <= SLOT_W'(c);
            u_valid         <= 1'b0;
        end else if (walk_first) begin
            has_available_r <= image_word;
            owned_checks_r  <= '0;
            for (int c = 0; c < C; c++) merged_into[c] <= SLOT_W'(c);
            u_valid         <= 1'b0;
        end else begin
            // apply the captured update (cycle T+1)
            if (u_valid) begin
                for (int k = 0; k < WIDTH; k++) begin
                    if (cap.mask[k]) begin
                        has_available_r[k] <= bank_still_available[k % BANKS];
                        owned_checks_r[k]  <= 1'b1;
                    end
                end
                for (int c = 0; c < C; c++)
                    if (is_named(merged_into[c])) merged_into[c] <= u_slot;
            end
            // seed (cycle S)
            if (seed_valid) owned_checks_r[seed_check] <= 1'b1;
            // capture the update (cycle T)
            u_valid <= upd_valid;
            if (upd_valid) begin
                u_checks    <= winner_checks;
                u_positions <= winner_positions;
                u_vw        <= upd_vw;
                u_named     <= upd_named;
                u_slot      <= slot;
            end
        end
    end

    // synthesis translate_off
    function automatic bit two_in_one_bank(input logic [CHECKS_BITS-1:0] checks);
        logic [BANKS-1:0]   seen;
        logic [INDEX_W-1:0] index;
        seen = '0;
        two_in_one_bank = 1'b0;
        for (int i = 0; i < CHECKS_PER_FAULT; i++) begin
            if (checks[i * (1 + INDEX_W)]) begin
                index = checks[i * (1 + INDEX_W) + 1 +: INDEX_W];
                if (seen[index[BANK_W-1:0]]) two_in_one_bank = 1'b1;
                seen[index[BANK_W-1:0]] = 1'b1;
            end
        end
    endfunction

    always_ff @(posedge clk) begin
        if ((seed_valid || upd_valid) && walk_busy)
            $error("GrowTables: seed or update during the walk");
        if (seed_valid && upd_valid)
            $error("GrowTables: seed and update in the same cycle");
        if (upd_valid && u_valid)
            $error("GrowTables: update in the cycle after an update");
        if (seed_valid && u_valid)
            $error("GrowTables: seed in the cycle after an update");
        if (upd_valid && two_in_one_bank(winner_checks))
            $error("GrowTables: two fault word entries in one bank");
        if (seed_valid && int'(seed_check) >= WIDTH)
            $error("GrowTables: seed check out of range");
    end
    // synthesis translate_on

endmodule
