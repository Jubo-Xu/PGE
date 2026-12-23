#include "pge/rref/rref_engine.hpp"

#include <stdexcept>

#include "log.hpp"

namespace emu {

RREFEngine::RREFEngine(sc_core::sc_module_name nm, int banks, int depth, int m,
                       int n_clusters, int n_logical, int stage2_steps, int named,
                       int slot_bits, bool late_verdict)
    : sc_core::sc_module(nm),
      banks_(banks), depth_(depth), width_(banks * depth), m_(m),
      n_clusters_(n_clusters), n_logical_(n_logical),
      stage1_merge_extend_("stage1", banks, depth, m, n_clusters, n_logical, named, slot_bits),
      stage2_classify_("stage2", banks * depth, m, n_logical, stage2_steps, late_verdict),
      stage3_t_sweep_("stage3", banks, depth, m),
      column_store_("column_store", banks, depth, banks * depth),
      stage1_out_M_prime_("s1_mp", m),
      stage1_out_L_new_("s1_ln", m),
      stage2_out_pivot_bit_("s2_pb", m),
      stage2_out_pivot_mask_("s2_pm", m),
      stage1_rd_en_("s1_re", banks),   stage1_wr_en_("s1_we", banks),
      stage1_rd_addr_("s1_ra", banks), stage1_wr_addr_("s1_wa", banks),
      stage1_wr_data_("s1_wd", banks),
      stage3_rd_en_("s3_re", banks),   stage3_wr_en_("s3_we", banks),
      stage3_rd_addr_("s3_ra", banks), stage3_wr_addr_("s3_wa", banks),
      stage3_wr_data_("s3_wd", banks),
      store_rd_en_("st_re", banks),   store_wr_en_("st_we", banks),
      store_rd_addr_("st_ra", banks), store_wr_addr_("st_wa", banks),
      store_wr_data_("st_wd", banks), store_rd_data_("st_rd", banks),
      sweep_active_("sweep_active") {
    if (banks < 1) throw std::invalid_argument("RREFEngine: banks must be >= 1");
    if (depth < 1) throw std::invalid_argument("RREFEngine: depth must be >= 1");
    if (m < 1)     throw std::invalid_argument("RREFEngine: m must be >= 1");

    // ---- clock and reset reach everything ----
    stage1_merge_extend_.clk(clk); stage1_merge_extend_.rst(rst);
    stage2_classify_.clk(clk);     stage2_classify_.rst(rst);
    stage3_t_sweep_.clk(clk);      stage3_t_sweep_.rst(rst);
    column_store_.clk(clk);        // the store has no reset: see banked_ram.hpp

    // ---- the fault stream goes straight into stage 1 ----
    stage1_merge_extend_.in_valid(in_valid);
    stage1_merge_extend_.in_last(in_last);
    stage1_merge_extend_.in_M(in_M);
    stage1_merge_extend_.in_c_idx(in_c_idx);
    stage1_merge_extend_.in_slot(in_slot);
    stage1_merge_extend_.in_named(in_named);
    stage1_merge_extend_.in_s_new(in_s_new);
    stage1_merge_extend_.in_L_new(in_L_new);

    // ---- stage 1 -> stage 2 ----
    stage1_merge_extend_.out_valid(stage1_out_valid_);
    stage1_merge_extend_.out_det_mask_final(stage1_out_det_mask_final_);
    stage1_merge_extend_.out_s_new(stage1_out_s_new_);
    stage1_merge_extend_.out_c_idx(stage1_out_c_idx_);
    stage2_classify_.in_valid(stage1_out_valid_);
    stage2_classify_.in_det_mask_final(stage1_out_det_mask_final_);
    stage2_classify_.in_s_new(stage1_out_s_new_);
    for (int j = 0; j < m_; ++j) {
        stage1_merge_extend_.out_M_prime[j](stage1_out_M_prime_[j]);
        stage1_merge_extend_.out_L_new[j](stage1_out_L_new_[j]);
        stage2_classify_.in_M_prime[j](stage1_out_M_prime_[j]);
        stage2_classify_.in_L_new[j](stage1_out_L_new_[j]);
    }

    // ---- stage 2 -> stage 3 (the verdict lands on signals; mux() gates it) ----
    stage2_classify_.out_valid(stage2_out_valid_);
    stage2_classify_.out_det_mask_final(stage2_out_det_mask_final_);
    stage2_classify_.out_n_logical(stage2_out_n_logical_);
    stage2_classify_.out_cluster_valid(stage2_out_cluster_valid_);
    stage2_classify_.out_verdict_valid(stage2_verdict_valid_);
    stage2_classify_.out_any_pivot(stage2_any_pivot_);
    stage3_t_sweep_.pre_valid(stage1_out_valid_);
    stage3_t_sweep_.pre_det_mask(stage1_out_det_mask_final_);
    stage3_t_sweep_.in_valid(stage2_out_valid_);
    stage3_t_sweep_.in_any_pivot(stage2_any_pivot_);
    stage3_t_sweep_.in_det_mask_final(stage2_out_det_mask_final_);
    for (int j = 0; j < m_; ++j) {
        stage2_classify_.out_pivot_bit[j](stage2_out_pivot_bit_[j]);
        stage2_classify_.out_pivot_mask[j](stage2_out_pivot_mask_[j]);
        stage3_t_sweep_.in_pivot_bit[j](stage2_out_pivot_bit_[j]);
        stage3_t_sweep_.in_pivot_mask[j](stage2_out_pivot_mask_[j]);
    }

    // update_finish feeds sweep_active_, so it lands on a signal; mux() copies it out.
    stage3_t_sweep_.update_finish(stage3_update_finish_);

    // ---- memory ports: each stage to its own set, the store to the mux ----
    for (int b = 0; b < banks_; ++b) {
        stage1_merge_extend_.rd_en[b](stage1_rd_en_[b]);
        stage1_merge_extend_.rd_addr[b](stage1_rd_addr_[b]);
        stage1_merge_extend_.wr_en[b](stage1_wr_en_[b]);
        stage1_merge_extend_.wr_addr[b](stage1_wr_addr_[b]);
        stage1_merge_extend_.wr_data[b](stage1_wr_data_[b]);

        stage3_t_sweep_.rd_en[b](stage3_rd_en_[b]);
        stage3_t_sweep_.rd_addr[b](stage3_rd_addr_[b]);
        stage3_t_sweep_.wr_en[b](stage3_wr_en_[b]);
        stage3_t_sweep_.wr_addr[b](stage3_wr_addr_[b]);
        stage3_t_sweep_.wr_data[b](stage3_wr_data_[b]);

        // rd_data is not demuxed: it fans out to both stages.
        stage1_merge_extend_.rd_data[b](store_rd_data_[b]);
        stage3_t_sweep_.rd_data[b](store_rd_data_[b]);

        column_store_.rd_en[b](store_rd_en_[b]);
        column_store_.rd_addr[b](store_rd_addr_[b]);
        column_store_.rd_data[b](store_rd_data_[b]);
        column_store_.wr_en[b](store_wr_en_[b]);
        column_store_.wr_addr[b](store_wr_addr_[b]);
        column_store_.wr_data[b](store_wr_data_[b]);
    }

    SC_HAS_PROCESS(RREFEngine);

    // Combinational: the store must see the address before the edge.
    SC_METHOD(mux);
    sensitive << stage2_out_valid_ << stage2_verdict_valid_ << sweep_active_ << stage3_update_finish_
              << stage1_out_c_idx_ << stage2_out_n_logical_
              << stage2_out_cluster_valid_;
    for (int b = 0; b < banks_; ++b)
        sensitive << stage1_rd_en_[b] << stage1_rd_addr_[b] << stage1_wr_en_[b]
                  << stage1_wr_addr_[b] << stage1_wr_data_[b]
                  << stage3_rd_en_[b] << stage3_rd_addr_[b] << stage3_wr_en_[b]
                  << stage3_wr_addr_[b] << stage3_wr_data_[b];

    // Clock only: rst is read as data inside (synchronous reset).
    SC_METHOD(tick);
    sensitive << clk.pos();
    dont_initialize();
}

RREFState RREFEngine::debug_state() const {
    RREFState state;

    // M_T, de-interleaved back into pi order (pi(c) = offset*banks + bank).
    state.M_T.resize(width_);
    for (int k = 0; k < width_; ++k)
        state.M_T[k] = column_store_.debug_word(column_store_.bank_of(k),
                                                column_store_.offset_of(k));

    state.b         = stage2_classify_.debug_b();
    state.s_prime   = stage2_classify_.debug_s_prime();
    state.n_logical = stage2_classify_.debug_n_logical();

    state.b_L.resize(n_logical_);
    for (int l = 0; l < n_logical_; ++l)
        state.b_L[l] = stage2_classify_.debug_b_L(l);

    state.det_mask.resize(n_clusters_);
    for (int c = 0; c < n_clusters_; ++c)
        state.det_mask[c] = stage1_merge_extend_.debug_det_mask(c);

    return state;
}

void RREFEngine::debug_poke_column(int k, const Bits& word) {
    column_store_.debug_poke(column_store_.bank_of(k), column_store_.offset_of(k), word);
}

void RREFEngine::mux() {
    // Stage 3 reads its first group in its in_valid cycle, so the select
    // includes that cycle directly.
    const bool stage3_owns_memory =
        stage2_out_valid_.read() || sweep_active_.read();

    for (int b = 0; b < banks_; ++b) {
        if (stage3_owns_memory) {
            store_rd_en_[b].write(stage3_rd_en_[b].read());
            store_rd_addr_[b].write(stage3_rd_addr_[b].read());
            store_wr_en_[b].write(stage3_wr_en_[b].read());
            store_wr_addr_[b].write(stage3_wr_addr_[b].read());
            store_wr_data_[b].write(stage3_wr_data_[b].read());
        } else {
            store_rd_en_[b].write(stage1_rd_en_[b].read());
            store_rd_addr_[b].write(stage1_rd_addr_[b].read());
            store_wr_en_[b].write(stage1_wr_en_[b].read());
            store_wr_addr_[b].write(stage1_wr_addr_[b].read());
            store_wr_data_[b].write(stage1_wr_data_[b].read());
        }
    }

    // The verdict, gated: zero unless this is the cycle it is valid in.
    const bool verdict_valid = stage2_verdict_valid_.read();
    out_valid.write(verdict_valid);
    out_n_logical.write(verdict_valid ? stage2_out_n_logical_.read() : 0);
    out_cluster_valid.write(verdict_valid &&
                            stage2_out_cluster_valid_.read());
    out_c_idx.write(verdict_valid ? stage1_out_c_idx_.read()
                                  : Bits(n_clusters_));

    out_update_finish.write(stage3_update_finish_.read());
}

void RREFEngine::tick() {
    if (rst.read()) {
        sweep_active_.write(false);
        return;
    }

    // ---- protocol checks (the `// synthesis translate_off` block of
    // RREFEngine.sv); both faults would silently corrupt N_L ----
    if (in_valid.read() && sweep_active_.read())
        log_error(name(), "transaction started while stage 3 sweeps");

    bool stage1_using_memory = false, stage3_using_memory = false;
    for (int b = 0; b < banks_; ++b) {
        if (stage1_rd_en_[b].read() || stage1_wr_en_[b].read())
            stage1_using_memory = true;
        if (stage3_rd_en_[b].read() || stage3_wr_en_[b].read())
            stage3_using_memory = true;
    }
    if (stage1_using_memory && stage3_using_memory)
        log_error(name(), "stage 1 and stage 3 both driving the store");

    // Set as stage 3 takes the ports, cleared on the edge committing its last
    // write (high throughout the update_finish cycle); the clear wins.
    if (stage3_update_finish_.read())        sweep_active_.write(false);
    else if (stage2_out_valid_.read())       sweep_active_.write(true);
}

}  // namespace emu
