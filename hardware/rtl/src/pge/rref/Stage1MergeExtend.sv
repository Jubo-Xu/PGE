// Stage1MergeExtend.sv - RREF transaction stage 1: merge, extend, build M'.
// SystemC twin: emulator/include/pge/rref/stage1_merge_extend.hpp.
//
// One transaction absorbs up to M faults, one per cycle, every input per fault
// (in_c_idx, in_s_new), in_last on the final one.  Per fault: cluster_mask |=
// the checks labelled with a named slot; new_i = in_M & ~absorbed goes to the
// write path (a plain write of e_k, idempotent, no read-during-write
// dependence); old_i = in_M & absorbed goes to the read path (XOR of the
// columns read in the same cycle).  On completion: det_mask_final =
// cluster_mask | all_new, M'_i = read_xor_i ^ new_i, check_label[k] <= in_slot
// (the surviving slot) for every k in det_mask_final, absorbed |=
// det_mask_final.  Cluster masks are stored as one slot number per check
// (check_label[W], meaningful where absorbed[k]); a transaction may name live
// slots only.  Unused slots are zero, so a short transaction needs nothing
// downstream.  n cycles for n faults, no stall, out_valid the cycle after the
// last fault; no state machine (transactions are sequential).  Reset is
// synchronous and reaches state only; the wide data registers have none.
`timescale 1ns / 1ps

module Stage1MergeExtend #(
    parameter int BANKS  = 16,
    parameter int DEPTH  = 40,
    parameter int M      = 4,                    // faults per transaction
    parameter int NCLUST = 70,                   // C, cluster slots
    parameter int NLOG   = 1,                    // L, observables
    parameter int WIDTH  = BANKS * DEPTH,
    parameter int ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter int CNT_W  = $clog2(M + 1),
    parameter int SLOT_W = (NCLUST <= 1) ? 1 : $clog2(NCLUST),
    parameter int NAMED  = NCLUST                // entries of in_named
) (
    input  logic clk,
    input  logic rst,                            // synchronous, active high

    // transaction stream: one fault per cycle
    input  logic                  in_valid,
    input  logic                  in_last,
    input  logic [WIDTH-1:0]      in_M,
    input  logic [NCLUST-1:0]     in_c_idx,
    // the slots of in_c_idx as a list of {slot, valid}; must name exactly
    // those slots (checked in simulation)
    input  logic [NAMED-1:0][SLOT_W:0] in_named,
    input  logic [SLOT_W-1:0]     in_slot,       // the surviving slot, the same on every beat
    input  logic [WIDTH-1:0]      in_s_new,
    input  logic [NLOG-1:0]       in_L_new,

    // to stage 2, valid for one cycle with out_valid
    output logic                         out_valid,
    output logic [M-1:0][WIDTH-1:0]      out_M_prime,
    output logic [WIDTH-1:0]             out_det_mask_final,
    output logic [WIDTH-1:0]             out_s_new,
    output logic [NCLUST-1:0]            out_c_idx,
    output logic [M-1:0][NLOG-1:0]       out_L_new,

    // BankedRAM (asynchronous read)
    output logic [BANKS-1:0]             rd_en,
    output logic [BANKS-1:0][ADDR_W-1:0] rd_addr,
    input  logic [BANKS-1:0][WIDTH-1:0]  rd_data,
    output logic [BANKS-1:0]             wr_en,
    output logic [BANKS-1:0][ADDR_W-1:0] wr_addr,
    output logic [BANKS-1:0][WIDTH-1:0]  wr_data
);

    // cluster masks: one slot number per check
    logic [WIDTH-1:0][SLOT_W-1:0] check_label;
    logic [WIDTH-1:0]             absorbed;   // checks some cluster has: the old/new split

    // per-transaction accumulators
    logic [WIDTH-1:0]  cluster_mask, all_new, all_s_new;
    logic [NCLUST-1:0] all_c_idx;

    // per-fault state, held until the transaction completes
    logic [M-1:0][WIDTH-1:0] new_per_fault, read_xor;
    logic [M-1:0][NLOG-1:0]  L_per_fault;

    logic [CNT_W-1:0] n_faults;

    // combinational: this fault's view and the memory ports
    logic             accepting;
    logic [WIDTH-1:0] cluster_now, new_i, old_i;

    assign accepting = in_valid;             // every beat is taken (sequential transactions)

    // is slot number s one of this fault's named slots (a few compares)
    function automatic logic is_named(input logic [SLOT_W-1:0] s);
        is_named = 1'b0;
        for (int i = 0; i < NAMED; i++)
            if (in_named[i][0] && in_named[i][SLOT_W:1] == s) is_named = 1'b1;
    endfunction
    // synthesis translate_off
    function automatic logic [NCLUST-1:0] named_onehot();
        named_onehot = '0;
        for (int i = 0; i < NAMED; i++)
            if (in_named[i][0] && int'(in_named[i][SLOT_W:1]) < NCLUST)
                named_onehot[in_named[i][SLOT_W:1]] = 1'b1;
    endfunction
    // synthesis translate_on

    // the accumulators are never cleared: they read as empty before the first beat
    logic              first;
    logic [WIDTH-1:0]  cluster_mask_eff, all_new_eff, all_s_new_eff;
    logic [NCLUST-1:0] all_c_idx_eff;
    assign first            = (n_faults == '0);
    assign cluster_mask_eff = first ? '0 : cluster_mask;
    assign all_new_eff      = first ? '0 : all_new;
    assign all_s_new_eff    = first ? '0 : all_s_new;
    assign all_c_idx_eff    = first ? '0 : all_c_idx;

    always_comb
        for (int k = 0; k < WIDTH; k++)
            cluster_now[k] = cluster_mask_eff[k] | (absorbed[k] & is_named(check_label[k]));

    assign new_i = in_M & ~absorbed;         // checks to extend -> write path
    assign old_i = in_M &  absorbed;         // checks to fetch  -> read path

    // in_M has at most one bit per bank and old / new partition it
    logic [BANKS-1:0]             rd_agen_en,   wr_agen_en;
    logic [BANKS-1:0][ADDR_W-1:0] rd_agen_addr, wr_agen_addr;
    logic [WIDTH-1:0]             rd_agen_next, wr_agen_next;  // always 0 here

    BankAddrGen #(.BANKS(BANKS), .DEPTH(DEPTH)) u_rd_agen (
        .mask(old_i), .en(rd_agen_en), .addr(rd_agen_addr),
        .next_mask(rd_agen_next));

    BankAddrGen #(.BANKS(BANKS), .DEPTH(DEPTH)) u_wr_agen (
        .mask(new_i), .en(wr_agen_en), .addr(wr_agen_addr),
        .next_mask(wr_agen_next));

    always_comb begin
        for (int b = 0; b < BANKS; b++) begin
            rd_en[b]   = accepting && rd_agen_en[b];
            rd_addr[b] = rd_agen_addr[b];
            wr_en[b]   = accepting && wr_agen_en[b];
            wr_addr[b] = wr_agen_addr[b];
            // the column written is e_k: new_i restricted to bank b
            wr_data[b] = '0;
            for (int j = 0; j < DEPTH; j++)
                wr_data[b][j*BANKS + b] = new_i[j*BANKS + b];
        end
    end

    // XOR of this fault's old columns (a disabled bank drives zero)
    logic [WIDTH-1:0] rd_xor;
    always_comb begin
        rd_xor = '0;
        for (int b = 0; b < BANKS; b++) rd_xor = rd_xor ^ rd_data[b];
    end

    // "now" values: the registers with this fault folded in, so the last
    // fault's edge completes the transaction
    logic [M-1:0][WIDTH-1:0] read_xor_now, new_per_fault_now;
    logic [M-1:0][NLOG-1:0]  L_per_fault_now;
    always_comb
        for (int i = 0; i < M; i++) begin
            // entry n_faults is this beat; entries above it read as empty
            read_xor_now[i]      = (i == int'(n_faults)) ? rd_xor   : (i < int'(n_faults)) ? read_xor[i]      : '0;
            new_per_fault_now[i] = (i == int'(n_faults)) ? new_i    : (i < int'(n_faults)) ? new_per_fault[i] : '0;
            L_per_fault_now[i]   = (i == int'(n_faults)) ? in_L_new : (i < int'(n_faults)) ? L_per_fault[i]   : '0;
        end

    logic [WIDTH-1:0]  all_new_now, all_s_new_now, det_mask_final_now;
    logic [NCLUST-1:0] all_c_idx_now;
    assign all_new_now        = all_new_eff   | new_i;
    assign all_s_new_now      = all_s_new_eff | in_s_new;
    assign all_c_idx_now      = all_c_idx_eff | in_c_idx;
    assign det_mask_final_now = cluster_now | all_new_now;

    // synthesis translate_off
    function automatic int first_set(input logic [WIDTH-1:0] v);
        first_set = -1;
        for (int k = WIDTH - 1; k >= 0; k--) if (v[k]) first_set = k;
    endfunction
    logic [SLOT_W-1:0] first_slot;   // in_slot of the transaction's first beat (check only)
    // synthesis translate_on

    // check_label writes (no reset: absorbed gates every use)
    always_ff @(posedge clk)
        if (accepting && in_last && all_c_idx_now != '0)
            for (int k = 0; k < WIDTH; k++)
                if (det_mask_final_now[k]) check_label[k] <= in_slot;

    // sequential
    always_ff @(posedge clk) begin
        if (rst) begin
            absorbed           <= '0;
            n_faults           <= '0;
            out_valid          <= 1'b0;
            out_c_idx          <= '0;
        end else begin
            out_valid <= 1'b0;

            // synthesis translate_off
            // protocol checks (inside this branch so rst is never read as data)
            if (accepting && n_faults == CNT_W'(M))
                $error("Stage1MergeExtend: more than M faults without in_last");
            // an empty c_idx means the caller lost track of the grown cluster
            if (accepting && named_onehot() != in_c_idx)
                $error("Stage1MergeExtend: in_named does not name the slots of in_c_idx");
            if (accepting && in_c_idx == '0)
                $error("Stage1MergeExtend: fault accepted with empty in_c_idx");
            // c_idx closure: every old check must lie inside a named cluster
            if (accepting && ((in_M & absorbed & ~cluster_now) != '0))
                $error("Stage1MergeExtend: fault touches absorbed check %0d outside its c_idx clusters (its slot: %0d)",
                       first_set(in_M & absorbed & ~cluster_now),
                       check_label[first_set(in_M & absorbed & ~cluster_now)]);
            // in_slot is one value per transaction and one of its clusters
            if (accepting && n_faults == '0) first_slot <= in_slot;
            if (accepting && n_faults != '0 && in_slot != first_slot)
                $error("Stage1MergeExtend: in_slot changed inside a transaction");
            if (accepting && in_last && all_c_idx_now != '0 && !all_c_idx_now[in_slot])
                $error("Stage1MergeExtend: in_slot is not one of the transaction's clusters");
            // synthesis translate_on

            if (accepting) begin                  // a gap in in_valid stalls
                n_faults <= n_faults + 1'b1;
                if (in_last) begin
                    out_c_idx <= all_c_idx_now;
                    out_valid <= 1'b1;
                    // the union of the masks grows only when a cluster was named
                    if (all_c_idx_now != '0) absorbed <= absorbed | det_mask_final_now;
                    n_faults  <= '0;              // the next beat starts a transaction
                end
            end
        end
    end

    // Data registers: no reset, no clear, no enable from the FIFO flags; the
    // accumulators follow their "now" value, entry n_faults takes this beat,
    // outputs are read only with out_valid.  Only newly absorbed rows take a
    // raw syndrome bit (out_s_new): older rows carry a transformed s'.
    always_ff @(posedge clk) begin
        cluster_mask <= cluster_now;
        all_new      <= all_new_now;
        all_s_new    <= all_s_new_now;
        all_c_idx    <= all_c_idx_now;
        for (int i = 0; i < M; i++)
            if (i == int'(n_faults)) begin
                new_per_fault[i] <= new_i;
                read_xor[i]      <= rd_xor;
                L_per_fault[i]   <= in_L_new;
            end
        for (int i = 0; i < M; i++) begin
            out_M_prime[i] <= read_xor_now[i] ^ new_per_fault_now[i];
            out_L_new[i]   <= L_per_fault_now[i];
        end
        out_det_mask_final <= det_mask_final_now;
        out_s_new          <= all_s_new_now & all_new_now;
    end

    // synthesis translate_off
    // input rule the registers above rely on: no beat, all-zero data
    always_ff @(posedge clk)
        if (!rst && !in_valid && (in_M != '0 || in_s_new != '0 || in_c_idx != '0 || in_L_new != '0))
            $error("Stage1MergeExtend: data inputs not zero without in_valid");
    // synthesis translate_on

endmodule
