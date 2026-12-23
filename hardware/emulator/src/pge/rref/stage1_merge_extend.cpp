#include "pge/rref/stage1_merge_extend.hpp"

#include <stdexcept>
#include <string>

#include "log.hpp"

namespace emu {

Stage1MergeExtend::Stage1MergeExtend(sc_core::sc_module_name nm, int banks,
                                     int depth, int m, int n_clusters,
                                     int n_logical, int named, int slot_bits)
    : sc_core::sc_module(nm),
      out_M_prime("out_M_prime", m),
      out_L_new("out_L_new", m),
      rd_en("rd_en", banks), rd_addr("rd_addr", banks),
      rd_data("rd_data", banks),
      wr_en("wr_en", banks), wr_addr("wr_addr", banks),
      wr_data("wr_data", banks),
      banks_(banks), depth_(depth), width_(banks * depth), m_(m),
      n_clusters_(n_clusters), n_logical_(n_logical),
      named_(named > 0 ? named : n_clusters), slot_bits_(slot_bits),
      agen_(banks, depth) {
    if (m < 1)          throw std::invalid_argument("Stage1: m must be >= 1");
    if (n_clusters < 1) throw std::invalid_argument("Stage1: n_clusters must be >= 1");
    if (n_logical < 1)  throw std::invalid_argument("Stage1: n_logical must be >= 1");
    if (slot_bits_ <= 0) { slot_bits_ = 1; while ((1 << slot_bits_) < n_clusters) ++slot_bits_; }

    check_label_.assign(width_, 0u);
    first_slot_ = 0;
    absorbed_ = Bits(width_);
    clear_transaction_state();

    // bank_mask_[b] = the pi indices stored in bank b (constant).
    bank_mask_.assign(banks_, Bits(width_));
    for (int b = 0; b < banks_; ++b)
        for (int j = 0; j < depth_; ++j)
            bank_mask_[b][j * banks_ + b] = 1;

    SC_HAS_PROCESS(Stage1MergeExtend);

    // Combinational: a fault's address is presented in the cycle it arrives.
    SC_METHOD(comb);
    sensitive << in_valid << in_M << in_c_idx << in_named << rst;

    // Clock only: rst is read as data inside (synchronous reset).
    SC_METHOD(tick);
    sensitive << clk.pos();
    dont_initialize();
}

// Everything a transaction accumulates, the per-fault registers included.
void Stage1MergeExtend::clear_transaction_state() {
    cluster_mask_ = Bits(width_);
    all_new_      = Bits(width_);
    all_s_new_    = Bits(width_);
    all_c_idx_    = Bits(n_clusters_);
    M_per_fault_.assign(m_, Bits(width_));
    new_per_fault_.assign(m_, Bits(width_));
    read_xor_.assign(m_, Bits(width_));
    L_per_fault_.assign(m_, Bits(n_logical_));
    n_faults_ = 0;
}

void Stage1MergeExtend::split_checks(Bits& cluster_now, Bits& new_i) const {
    const Bits M    = in_M.read();
    const Bits named = in_named.read();

    cluster_now = cluster_mask_;
    for (int i = 0; i < width_; ++i)      // the named clusters' checks
        if (absorbed_[i] && named_has(named, named_, slot_bits_, check_label_[i]))
            cluster_now[i] = 1;

    // new/old against the union register, not cluster_now (see the header)
    new_i = Bits(width_);
    for (int i = 0; i < width_; ++i)
        new_i[i] = (M[i] && !absorbed_[i]) ? 1 : 0;
}

void Stage1MergeExtend::comb() {
    if (rst.read() || !in_valid.read()) {
        for (int b = 0; b < banks_; ++b) {
            rd_en[b].write(false);
            rd_addr[b].write(0);
            wr_en[b].write(false);
            wr_addr[b].write(0);
            wr_data[b].write(Bits(width_));
        }
        return;
    }

    Bits cluster_now, new_i;
    split_checks(cluster_now, new_i);

    // in_M has at most one bit per bank, so old / new each claim a bank alone.
    const Bits M = in_M.read();
    Bits old_i(width_);
    for (int i = 0; i < width_; ++i)
        old_i[i] = (M[i] && absorbed_[i]) ? 1 : 0;

    const BankAddrs rd_agen = agen_.eval(old_i);
    const BankAddrs wr_agen = agen_.eval(new_i);

    for (int b = 0; b < banks_; ++b) {
        rd_en[b].write(rd_agen.en[b] != 0);
        rd_addr[b].write(static_cast<uint32_t>(rd_agen.addr[b]));

        wr_en[b].write(wr_agen.en[b] != 0);
        wr_addr[b].write(static_cast<uint32_t>(wr_agen.addr[b]));

        // new_i restricted to bank b is e_k (at most one bit there).
        Bits w(width_);
        if (wr_agen.en[b])
            for (int i = 0; i < width_; ++i)
                if (bank_mask_[b][i] && new_i[i]) w[i] = 1;
        wr_data[b].write(w);
    }
}

// Record this fault: cluster mask, new/old split, accumulators, and the XOR of
// its old columns (answered by the store within this cycle).
void Stage1MergeExtend::accept_fault() {
    if (n_faults_ >= m_)
        throw std::runtime_error(
            "Stage1: more than m faults without in_last — protocol violation");

    Bits cluster_now, new_i;
    split_checks(cluster_now, new_i);
    // c_idx closure: every old check must lie inside a named cluster
    {
        const Bits M = in_M.read();
        for (int i = 0; i < width_; ++i)
            if (M[i] && absorbed_[i] && !cluster_now[i]) {
                log_error(name(), "fault touches absorbed check " + std::to_string(i) +
                          " outside its c_idx clusters (its slot: " +
                          std::to_string(check_label_[i]) + ")");
                break;
            }
    }
    cluster_mask_ = cluster_now;

    // the surviving slot is one value for the whole transaction
    if (n_faults_ == 0) first_slot_ = in_slot.read();
    else if (in_slot.read() != first_slot_)
        log_error(name(), "in_slot changed inside a transaction");

    M_per_fault_[n_faults_]   = in_M.read();
    new_per_fault_[n_faults_] = new_i;
    L_per_fault_[n_faults_]   = in_L_new.read();

    const Bits snew = in_s_new.read();
    const Bits cidx = in_c_idx.read();
    if (!(named_to_onehot(in_named.read(), named_, slot_bits_, n_clusters_) == cidx))
        log_error(name(), "in_named does not name the slots of in_c_idx");
    for (int i = 0; i < width_; ++i) {
        if (new_i[i]) all_new_[i]   = 1;
        if (snew[i])  all_s_new_[i] = 1;
    }
    for (int c = 0; c < n_clusters_; ++c)
        if (cidx[c]) all_c_idx_[c] = 1;

    // The old columns: a disabled bank drives zero, so every bank is XORed.
    Bits acc(width_);
    for (int b = 0; b < banks_; ++b) {
        const Bits& d = rd_data[b].read();
        for (int i = 0; i < width_ && i < static_cast<int>(d.size()); ++i) acc[i] ^= d[i];
    }
    read_xor_[n_faults_] = acc;
    ++n_faults_;
}

void Stage1MergeExtend::complete_transaction() {
    Bits final_mask(width_);
    for (int i = 0; i < width_; ++i)
        final_mask[i] = (cluster_mask_[i] || all_new_[i]) ? 1 : 0;

    for (int i = 0; i < m_; ++i) {
        Bits mp(width_);
        for (int k = 0; k < width_; ++k)
            // old columns from read_xor_, new ones from new_per_fault_
            mp[k] = read_xor_[i][k] ^ new_per_fault_[i][k];
        out_M_prime[i].write(mp);
        out_L_new[i].write(L_per_fault_[i]);
    }
    out_det_mask_final.write(final_mask);
    // Only newly absorbed rows may take a raw syndrome bit (earlier rows carry
    // a transformed s').
    Bits s_out(width_);
    for (int i = 0; i < width_; ++i)
        s_out[i] = (all_s_new_[i] && all_new_[i]) ? 1 : 0;
    out_s_new.write(s_out);
    out_c_idx.write(all_c_idx_);
    out_valid.write(true);

    // commit the merged mask: every check of it now belongs to the surviving slot
    if (all_c_idx_.any()) {
        const uint32_t survivor = in_slot.read();
        if (survivor >= uint32_t(n_clusters_) || !all_c_idx_[survivor])
            log_error(name(), "in_slot is not one of the transaction's clusters");
        for (int k = 0; k < width_; ++k)
            if (final_mask[k]) { check_label_[k] = survivor; absorbed_[k] = 1; }
    }

    clear_transaction_state();
}

void Stage1MergeExtend::tick() {
    if (rst.read()) {
        absorbed_ = Bits(width_);
        clear_transaction_state();
        out_valid.write(false);
        for (int i = 0; i < m_; ++i) {
            out_M_prime[i].write(Bits(width_));
            out_L_new[i].write(Bits(n_logical_));
        }
        out_det_mask_final.write(Bits(width_));
        out_s_new.write(Bits(width_));
        out_c_idx.write(Bits(n_clusters_));
        return;
    }

    out_valid.write(false);
    if (in_valid.read()) {                // a gap in in_valid simply stalls
        accept_fault();                   // this fault and its columns
        if (in_last.read()) complete_transaction();
    }
}

}  // namespace emu
