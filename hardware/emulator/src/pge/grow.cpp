// grow.cpp - see grow.hpp.
#include "pge/grow.hpp"

#include <stdexcept>
#include <string>

#include "log.hpp"

namespace emu {

Grow::Grow(sc_core::sc_module_name nm, const GrowParams& p)
    : sc_core::sc_module(nm),
      paused("paused", clusters_of(p)),
      unpause_round("unpause_round", clusters_of(p)),
      p_(p), clusters_(clusters_of(p)),
      tables_("tables", p.width, p.banks, p.dmax, p.vw_bits, p.slot_bits, clusters_of(p),
              p.checks_per_fault, p.index_bits, p.pos_bits),
      scan_("scan", p.banks, p.width / p.banks, p.dmax, p.entries, p.n_fault, p.fid_bits,
            p.weight_bits, p.vw_bits, p.m, p.checks_per_fault, p.index_bits, p.pos_bits,
            p.n_obs + p.round_bits, p.min_tree_stages),
      check_("check", p.checks_per_fault, p.slot_bits, clusters_of(p), p.n_obs, p.round_bits),
      fifo_("fifo", p.width, p.n_obs, p.slot_bits, clusters_of(p), p.m, p.checks_per_fault + 1,
            p.fifo_bypass),
      engine_("engine", p.rref_banks, p.rref_depth, p.m, clusters_of(p), p.n_obs, p.stage2_steps,
              p.checks_per_fault + 1, p.slot_bits, p.late_verdict),
      tables_owner_valid_("tables_owner_valid", p.checks_per_fault),
      tables_owner_slot_("tables_owner_slot", p.checks_per_fault),
      scan_rd_offset_("scan_rd_offset", p.banks),
      tables_available_word_("tables_available_word", p.banks),
      tables_dp_word_("tables_dp_word", p.banks) {
    if (p.width != p.banks * (p.width / p.banks))
        throw std::invalid_argument("Grow: width must be a multiple of banks");
    if (p.rref_banks * p.rref_depth != p.width)
        throw std::invalid_argument("Grow: rref_banks * rref_depth must equal width");
    if (clusters_ < 1 || clusters_ > (1 << p.slot_bits))
        throw std::invalid_argument("Grow: clusters must be in 1 .. 1 << slot_bits");

    // --- tables ---
    tables_.clk(clk); tables_.rst(rst);
    tables_.shot_reset(shot_reset);
    tables_.walk_busy(tables_walk_busy_);
    for (int b = 0; b < p_.banks; ++b) {
        tables_.rd_offset[b](scan_rd_offset_[b]);
        tables_.available_word[b](tables_available_word_[b]);
        tables_.dp_word[b](tables_dp_word_[b]);
    }
    for (int i = 0; i < p_.checks_per_fault; ++i) {
        tables_.owner_valid[i](tables_owner_valid_[i]);
        tables_.owner_slot[i](tables_owner_slot_[i]);
    }
    tables_.slot(tables_slot_);
    tables_.cluster_row(tables_cluster_row_);
    tables_.has_available(tables_has_available_);
    tables_.owned_checks(tables_owned_checks_);
    tables_.seed_valid(seed_valid); tables_.seed_check(seed_check); tables_.seed_slot(seed_slot);
    tables_.winner_checks(scan_winner_checks_);
    tables_.winner_positions(scan_winner_positions_);
    tables_.winner_mask(tables_winner_mask_);
    tables_.upd_valid(tables_upd_valid_);
    tables_.upd_vw(scan_winner_vw_);
    tables_.upd_named(check_named_);

    // --- scan ---
    scan_.clk(clk); scan_.rst(rst);
    scan_.step_start(start);
    scan_.cluster_checks(tables_cluster_row_);
    scan_.has_available(tables_has_available_);
    for (int b = 0; b < p_.banks; ++b) {
        scan_.rd_offset[b](scan_rd_offset_[b]);
        scan_.available_word[b](tables_available_word_[b]);
        scan_.dp_word[b](tables_dp_word_[b]);
    }
    scan_.winner_valid(scan_winner_valid_); scan_.winner_found(scan_winner_found_);
    scan_.winner_fault(scan_winner_fault_); scan_.winner_vw(scan_winner_vw_);
    scan_.winner_checks(scan_winner_checks_); scan_.winner_positions(scan_winner_positions_);
    scan_.winner_info(scan_winner_info_);
    scan_.step_done(scan_step_done_); scan_.busy(scan_busy_);

    // --- fault check ---
    check_.winner_valid(scan_winner_valid_); check_.winner_found(scan_winner_found_);
    check_.winner_info(scan_winner_info_);
    for (int i = 0; i < p_.checks_per_fault; ++i) {
        check_.owner_valid[i](tables_owner_valid_[i]);
        check_.owner_slot[i](tables_owner_slot_[i]);
    }
    check_.slot(slot_r_); check_.current_round(round_r_);
    for (int c = 0; c < clusters_; ++c) {
        check_.paused[c](paused[c]);
        check_.unpause_round[c](unpause_round[c]);
    }
    check_.future(check_future_); check_.absorb(check_absorb_);
    check_.partners(check_partners_); check_.c_idx(check_c_idx_); check_.named(check_named_); check_.l_bits(check_l_bits_);
    check_.pause_valid(check_pause_valid_); check_.pause_round(check_pause_round_);

    // --- fifo ---
    fifo_.clk(clk); fifo_.rst(rst); fifo_.clear(shot_reset);
    fifo_.push(fifo_push_);
    fifo_.push_mask(tables_winner_mask_);
    fifo_.push_syndrome(syndrome_r_);
    fifo_.push_l_bits(check_l_bits_); fifo_.push_c_idx(check_c_idx_); fifo_.push_named(check_named_);
    fifo_.push_last(scan_step_done_);
    fifo_.push_empty_last(fifo_push_empty_last_); fifo_.push_slot(slot_r_);
    fifo_.update_finish(engine_update_finish_);
    fifo_.valid(fifo_valid_); fifo_.last(fifo_last_);
    fifo_.M(fifo_M_); fifo_.s_new(fifo_s_new_); fifo_.L_new(fifo_L_new_); fifo_.c_idx(fifo_c_idx_); fifo_.named(fifo_named_);
    fifo_.slot(fifo_slot_);
    fifo_.empty(fifo_empty_);

    // --- engine ---
    engine_.clk(clk); engine_.rst(engine_rst_);
    engine_.in_valid(fifo_valid_); engine_.in_last(fifo_last_);
    engine_.in_M(fifo_M_); engine_.in_c_idx(fifo_c_idx_); engine_.in_named(fifo_named_);
    engine_.in_slot(fifo_slot_);
    engine_.in_s_new(fifo_s_new_); engine_.in_L_new(fifo_L_new_);
    engine_.out_valid(engine_out_valid_); engine_.out_n_logical(engine_n_logical_);
    engine_.out_cluster_valid(engine_cluster_valid_); engine_.out_c_idx(engine_c_idx_);
    engine_.out_update_finish(engine_update_finish_);

    SC_METHOD(comb);
    sensitive << rst << shot_reset << start << start_slot << state_ << slot_r_
              << tables_walk_busy_ << tables_owned_checks_
              << scan_winner_valid_ << scan_step_done_ << check_absorb_ << sent_a_beat_
              << engine_out_valid_ << engine_cluster_valid_ << engine_n_logical_
              << done_no_beat_ << prev_valid_r_ << n_logical_r_ << partners_r_
              << pause_req_r_ << pause_round_r_ << found_any_;

    SC_METHOD(tick);
    sensitive << clk.pos();
}

void Grow::load_bank(int b, const std::string& base_path, const std::string& fault_path,
                     const std::string& weight_path, const std::string& available_path,
                     const std::string& fmt) {
    scan_.load_bank(b, base_path, fault_path, weight_path, fmt);
    tables_.load_bank_image_mem_file(b, available_path, fmt);
}

void Grow::load_fault_tables(const std::string& checks_path, const std::string& positions_path,
                             const std::string& info_path, const std::string& fmt) {
    scan_.load_fault_tables(checks_path, positions_path, info_path, fmt);
}

void Grow::load_has_available_image(const std::string& path, const std::string& fmt) {
    tables_.load_has_available_image_mem_file(path, fmt);
}

void Grow::comb() {
    const uint32_t g = start.read() ? start_slot.read() : slot_r_.read();
    tables_slot_.write(g);
    engine_rst_.write(rst.read() || shot_reset.read());

    // this winner is absorbed: table update and beat
    const bool absorbed = scan_winner_valid_.read() && check_absorb_.read();
    tables_upd_valid_.write(absorbed);
    fifo_push_.write(absorbed);
    // the step ends on a winner that sends no beat, after beats were sent
    fifo_push_empty_last_.write(scan_winner_valid_.read() && scan_step_done_.read() &&
                                !check_absorb_.read() && sent_a_beat_.read());

    busy.write(state_.read() != S_IDLE || tables_walk_busy_.read());
    owned_checks.write(tables_owned_checks_.read());

    // done: the engine's verdict if a beat was sent, else the register pulse
    const bool sent = sent_a_beat_.read();
    const bool d = (state_.read() == S_WAIT_RESULT && sent && engine_out_valid_.read()) ||
                   done_no_beat_.read();
    done.write(d);
    cluster_valid.write(d && (sent ? engine_cluster_valid_.read() : prev_valid_r_.read()));
    n_logical.write(d ? (sent ? engine_n_logical_.read() : n_logical_r_.read()) : 0);
    merged_clusters.write(d ? partners_r_.read() : Bits(clusters_));
    pause_req.write(d && pause_req_r_.read());
    pause_round.write(d && pause_req_r_.read() ? pause_round_r_.read() : 0);
    stuck.write(d && !found_any_.read() && !pause_req_r_.read() && !prev_valid_r_.read());
}

void Grow::tick() {
    if (rst.read()) {
        state_ = S_IDLE;
        slot_r_ = 0; round_r_ = 0; syndrome_r_ = Bits(p_.width); prev_valid_r_ = false;
        sent_a_beat_ = false; found_any_ = false; pause_req_r_ = false; done_no_beat_ = false;
        partners_r_ = Bits(clusters_); pause_round_r_ = 0;
        n_logical_r_ = 0;
        return;
    }
    const bool st = start.read(), sd = seed_valid.read();
    if ((st || sd) && busy.read())       log_error(name(), "start or seed while busy");
    if (st && sd)                        log_error(name(), "start and seed in one cycle");
    if (st && start_slot.read() >= uint32_t(clusters_)) log_error(name(), "start_slot out of range");
    if (sd && seed_slot.read() >= uint32_t(clusters_))  log_error(name(), "seed_slot out of range");
    if (shot_reset.read() && state_.read() != S_IDLE)   log_error(name(), "shot_reset during a step");

    // the global N_L, held across steps; the engine's registers clear on shot_reset
    if (engine_out_valid_.read()) n_logical_r_ = engine_n_logical_.read();
    if (shot_reset.read())        n_logical_r_ = 0;

    done_no_beat_ = false;   // a one-cycle pulse

    switch (state_.read()) {
    case S_IDLE:
        if (st) {
            slot_r_ = start_slot.read(); round_r_ = current_round.read();
            syndrome_r_ = syndrome.read(); prev_valid_r_ = prev_cluster_valid.read();
            sent_a_beat_ = false; found_any_ = false; pause_req_r_ = false;
            partners_r_ = Bits(clusters_); pause_round_r_ = 0;
            state_ = S_STEPPING;
        }
        break;

    case S_STEPPING:
        if (scan_winner_valid_.read()) {
            if (scan_winner_found_.read()) found_any_ = true;
            if (check_absorb_.read()) {
                sent_a_beat_ = true;
                Bits u = partners_r_.read();
                const Bits& pt = check_partners_.read();
                for (int c = 0; c < clusters_; ++c) if (pt[c]) u[c] = 1;
                partners_r_ = u;
            }
            if (check_pause_valid_.read()) {
                pause_req_r_ = true;
                if (check_pause_round_.read() > pause_round_r_.read())
                    pause_round_r_ = check_pause_round_.read();
            }
            if (scan_step_done_.read()) {
                state_ = S_WAIT_RESULT;
                if (!sent_a_beat_.read() && !check_absorb_.read()) done_no_beat_ = true;
            }
        }
        break;

    case S_WAIT_RESULT:
        if (done.read()) state_ = S_IDLE;
        break;
    }
}

}  // namespace emu
