#include "pge/scan.hpp"

#include <stdexcept>

#include "log.hpp"

namespace emu {

namespace {
int log2_exact(int n) {
    int b = 0;
    while ((1 << b) < n) ++b;
    if ((1 << b) != n) throw std::invalid_argument("Scan: banks must be a power of two");
    return b;
}
uint32_t bits_to_u32(const Bits& b, int lo, int n) {
    uint32_t v = 0;
    for (int i = 0; i < n; ++i)
        if (lo + i < int(b.size()) && b[lo + i]) v |= (1u << i);
    return v;
}
}  // namespace

Scan::Scan(sc_core::sc_module_name nm, int banks, int depth, int dmax, int entries,
           int n_fault, int fid_bits, int weight_bits, int vw_bits, int m,
           int slots, int index_bits, int pos_bits, int info_bits,
           int min_tree_stages)
    : sc_core::sc_module(nm),
      rd_offset("rd_offset", banks), available_word("available_word", banks),
      dp_word("dp_word", banks),
      banks_(banks), depth_(depth), width_(banks * depth), dmax_(dmax), m_(m),
      slots_(slots), index_bits_(index_bits), pos_bits_(pos_bits),
      bank_bits_(log2_exact(banks)),
      stepper_("stepper", banks, depth),
      bank_("bank"), excl_("excl"),
      tree_("tree", banks, min_tree_stages),
      rmin_("rmin"),
      words_("words", n_fault, slots * (1 + index_bits), slots * pos_bits, info_bits),
      issue_offset_("issue_offset", banks),
      bank_in_valid_("bank_in_valid", banks), bank_rd_offset_("bank_rd_offset", banks),
      bank_excluded_("bank_excluded", banks), excl_word_("excl_word", banks),
      cand_valid_("cand_valid", banks), bank_last_("bank_last", banks),
      cand_vw_("cand_vw", banks), cand_fault_("cand_fault", banks),
      add_valid_("add_valid", banks), excl_full_("excl_full", banks),
      add_offset_("add_offset", banks), add_position_("add_position", banks) {
    if (m < 1) throw std::invalid_argument("Scan: m must be >= 1");

    bank_.init(banks, [&](const char* n, std::size_t) {
        return new BankCandidate(n, depth, dmax, entries, fid_bits, weight_bits, vw_bits);
    });
    excl_.init(banks, [&](const char* n, std::size_t) {
        return new ExclusionList(n, depth, dmax, m > 1 ? m - 1 : 1);
    });

    // --- stepper ---
    stepper_.clk(clk); stepper_.rst(rst);
    stepper_.sweep_start(sweep_start_);
    stepper_.boundary_mask(boundary_now_);
    stepper_.issue_valid(issue_valid_);
    for (int b = 0; b < banks_; ++b) stepper_.issue_offset[b](issue_offset_[b]);
    stepper_.last_issue(last_issue_);
    stepper_.busy(stepper_busy_);

    // --- banks and their exclusion lists ---
    for (int b = 0; b < banks_; ++b) {
        BankCandidate& bc = bank_[b];
        bc.clk(clk); bc.rst(rst);
        bc.in_valid(bank_in_valid_[b]);
        bc.in_offset(issue_offset_[b]);
        bc.in_last(last_issue_);
        bc.use_cache(use_cache_);
        bc.rd_offset(bank_rd_offset_[b]);
        bc.available_word(available_word[b]);
        bc.dp_word(dp_word[b]);
        bc.excluded_word(bank_excluded_[b]);
        bc.cand_valid(cand_valid_[b]);
        bc.cand_vw(cand_vw_[b]);
        bc.cand_fault(cand_fault_[b]);
        bc.out_last(bank_last_[b]);

        ExclusionList& xl = excl_[b];
        xl.clk(clk); xl.rst(rst);
        xl.step_start(excl_clear_);
        xl.add_valid(add_valid_[b]);
        xl.add_offset(add_offset_[b]);
        xl.add_position(add_position_[b]);
        xl.q_offset(issue_offset_[b]);
        xl.excluded_word(excl_word_[b]);
        xl.full(excl_full_[b]);
    }

    // --- tree ---
    tree_.clk(clk); tree_.rst(rst);
    tree_.cand_valid(cand_valid_bits_);
    for (int b = 0; b < banks_; ++b) {
        tree_.cand_vw[b](cand_vw_[b]);
        tree_.cand_fault[b](cand_fault_[b]);
    }
    tree_.in_last(bank_last_[0]);          // all banks agree; checked in tick()
    tree_.min_valid(tree_valid_);
    tree_.min_vw(tree_vw_);
    tree_.min_fault(tree_fault_);
    tree_.out_last(tree_last_);

    // --- running minimum ---
    rmin_.clk(clk); rmin_.rst(rst);
    rmin_.cand_valid(tree_valid_);
    rmin_.cand_vw(tree_vw_);
    rmin_.cand_fault(tree_fault_);
    rmin_.in_last(tree_last_);
    rmin_.fetch_valid(fetch_valid_);
    rmin_.fetch_fault(fetch_fault_);
    rmin_.winner_valid(rm_winner_valid_);
    rmin_.winner_found(rm_found_);
    rmin_.winner_vw(rm_vw_);
    rmin_.winner_fault(rm_fault_);

    // --- fault words ---
    words_.clk(clk); words_.rst(rst);
    words_.fetch_valid(fetch_valid_);
    words_.fetch_fault(fetch_fault_);
    words_.word_valid(word_valid_);
    words_.word_fault(word_fault_);
    words_.word_checks(word_checks_);
    words_.word_positions(word_positions_);
    words_.word_info(word_info_);

    SC_HAS_PROCESS(Scan);

    SC_METHOD(comb);
    sensitive << step_start << cluster_checks << has_available << boundary_
              << issue_valid_ << state_ << found_
              << rm_winner_valid_ << rm_found_ << rm_vw_ << rm_fault_
              << word_valid_ << word_checks_ << word_positions_ << word_info_;
    for (int b = 0; b < banks_; ++b)
        sensitive << issue_offset_[b] << excl_word_[b] << cand_valid_[b];

    SC_METHOD(tick);
    sensitive << clk.pos();     // clock only; rst read as data inside
    dont_initialize();
}

// --------------------------------------------------------------------------
void Scan::comb() {
    const bool start   = step_start.read();
    const bool wv      = rm_winner_valid_.read();
    const bool found   = rm_found_.read();
    const int  n_found = found_.read();
    const bool sweeping = state_.read() == S_SWEEPING;

    // --- the boundary the stepper walks: fresh on start, latched afterwards ---
    if (start) {
        Bits b(width_);
        const Bits& cc = cluster_checks.read();
        const Bits& ha = has_available.read();
        for (int i = 0; i < width_; ++i) b[i] = cc[i] & ha[i];
        boundary_now_.write(b);
    } else {
        boundary_now_.write(boundary_.read());
    }

    // --- in the winner cycle: another sweep, or the step is done ---
    const bool more = sweeping && wv && found && (n_found + 1 < m_);
    const bool done = sweeping && wv && !more;
    sweep_start_.write(start || more);
    done_now_.write(done);
    starting_.write(start);

    // --- banks: valid from the stepper, exclusion words forced to 0 on start ---
    // (a not-yet-driven signal is an empty vector: read it as all-zero)
    const Bits& iv = issue_valid_.read();
    Bits cv(banks_);
    for (int b = 0; b < banks_; ++b) {
        bank_in_valid_[b].write(b < int(iv.size()) && iv[b] != 0);
        bank_excluded_[b].write(start ? Bits(dmax_) : excl_word_[b].read());
        rd_offset[b].write(issue_offset_[b].read());
        cv[b] = cand_valid_[b].read() ? 1 : 0;
    }
    cand_valid_bits_.write(cv);

    // dp cache: real table during sweep 1 (the step_start cycle forced), cache
    // from the first winner on.
    use_cache_.write(!start && (n_found > 0 || (wv && found)));
    excl_clear_.write(start);

    // --- decode the winner's words into the per-bank exclusion adds ---
    // fault_to_checks: slot i = {valid at bit 0, index above}, bank = index &
    // (B-1), offset = index >> bank_bits; fault_positions: slot i = position.
    // The step's last winner is not added (the lists hold m-1 entries).
    const bool add = more;
    const Bits& wc = word_checks_.read();
    const Bits& wp = word_positions_.read();
    const int slot_bits = 1 + index_bits_;
    for (int b = 0; b < banks_; ++b) {
        bool v = false; uint32_t off = 0, pos = 0;
        if (add) {
            for (int i = 0; i < slots_; ++i) {
                const int lo = i * slot_bits;
                if (lo < int(wc.size()) && wc[lo]) {
                    const uint32_t idx = bits_to_u32(wc, lo + 1, index_bits_);
                    if (int(idx & uint32_t(banks_ - 1)) == b) {
                        v = true;
                        off = idx >> bank_bits_;
                        pos = bits_to_u32(wp, i * pos_bits_, pos_bits_);
                    }
                }
            }
        }
        add_valid_[b].write(v);
        add_offset_[b].write(off);
        add_position_[b].write(pos);
    }

    // --- outputs ---
    const bool report = sweeping && wv;
    winner_valid.write(report);
    winner_found.write(report && found);
    winner_fault.write(report && found ? rm_fault_.read() : 0);
    winner_vw.write(report && found ? rm_vw_.read() : 0);
    winner_checks.write(report && found ? wc : Bits(wc.size()));
    winner_positions.write(report && found ? wp : Bits(wp.size()));
    winner_info.write(report && found ? word_info_.read() : Bits(word_info_.read().size()));
    step_done.write(done);
    busy.write(sweeping || start);
}

// --------------------------------------------------------------------------
void Scan::tick() {
    if (rst.read()) {
        state_.write(S_IDLE);
        boundary_.write(Bits(width_));
        found_.write(0);
        return;
    }

    // consistency checks (simulation only)
    for (int b = 1; b < banks_; ++b)
        if (bank_last_[b].read() != bank_last_[0].read())
            log_error(name(), "marker out of step across banks");
    if (rm_winner_valid_.read() && rm_found_.read() && !word_valid_.read())
        log_error(name(), "winner reported without its fault words");

    switch (state_.read()) {
    case S_IDLE:
        if (starting_.read()) {
            boundary_.write(boundary_now_.read());
            found_.write(0);
            state_.write(S_SWEEPING);        // sweep 1 issued in this cycle
        }
        break;

    case S_SWEEPING:
        if (starting_.read())
            log_error(name(), "step_start while a step is in progress");
        if (rm_winner_valid_.read()) {
            if (rm_found_.read()) found_.write(found_.read() + 1);
            if (done_now_.read()) state_.write(S_IDLE);
            // otherwise the next sweep already started this cycle: stay
        }
        break;

    default:
        log_error(name(), "invalid state");
        state_.write(S_IDLE);
        break;
    }
}

// --------------------------------------------------------------------------
void Scan::load_bank(int b, const std::string& base_path, const std::string& fault_path,
                     const std::string& weight_path, const std::string& fmt) {
    bank_[b].load_mem_files(base_path, fault_path, weight_path, fmt);
}

void Scan::load_fault_tables(const std::string& checks_path,
                             const std::string& positions_path,
                             const std::string& info_path, const std::string& fmt) {
    words_.load_mem_files(checks_path, positions_path, info_path, fmt);
}

}  // namespace emu
