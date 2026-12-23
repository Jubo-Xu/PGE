// frontier.hpp - growth frontier of one shot: the faults each boundary detector
// still offers, their virtual weights, and the selection of a cluster's m
// cheapest candidates (counterpart of the hardware's CheckTables + Scan).
//
// dp[d] = cheapest virtual weight at which d was reached (0 for a seed);
// avail = one bit per adjacency entry (rows sorted by weight); row_first[d] /
// row_min[d] = the row's first available entry and the candidate it offers,
// cached so that select() can skip rows that cannot change the result.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "bits.hpp"
#include "model.hpp"
#include "quant.hpp"

namespace pge {

template <bool FIXED>
class Frontier {
public:
    using Val = typename Num<FIXED>::Val;

    struct Candidate {
        Val vw;
        int32_t j;
    };

    struct Counters {
        int64_t rows_scanned = 0;    // boundary rows looked at
        int64_t rows_processed = 0;  // rows whose entries were read
        int64_t candidates = 0;      // distinct candidates collected
    };

    Frontier(const Model& m, const Num<FIXED>& num) : m_(m), num_(num) {
        W_ = m.n_det;
        w_vw_.resize(m.n_faults);
        for (int32_t j = 0; j < m.n_faults; ++j) w_vw_[j] = Val(m.vw_key[j]);
        dp_.assign(W_, num_.vw_inf());
        avail_.assign((m.check_fault.size() + 63) / 64 + 1, 0);
        row_first_.assign(W_, -1);
        row_min_.assign(W_, num_.vw_inf());
        is_boundary_.assign(W_, 0);
        cand_stamp_.assign(m.n_faults, 0);
        cand_vw_.assign(m.n_faults, Val{});
    }

    void reset() {
        std::fill(dp_.begin(), dp_.end(), num_.vw_inf());
        std::fill(avail_.begin(), avail_.end(), ~uint64_t(0));
        std::fill(is_boundary_.begin(), is_boundary_.end(), 0);
        for (int32_t d = 0; d < W_; ++d) {
            row_first_[d] = m_.check_fault_ptr[d + 1] > m_.check_fault_ptr[d] ? 0 : -1;
            row_min_[d] = num_.vw_inf();   // dp is inf until the row is reached
        }
        counters_ = Counters{};
    }

    // Detector d joined a cluster: a boundary row until its last entry is absorbed.
    void enter(int32_t d) { is_boundary_[d] = 1; }
    bool is_boundary(int32_t d) const { return is_boundary_[d] != 0; }

    // Detector d seeds a cluster: distance 0.
    void seed(int32_t d) {
        enter(d);
        if (Val{} < dp_[d]) dp_[d] = Val{};
        refresh_row_min(d);
    }

    const Counters& counters() const { return counters_; }

    // The m cheapest candidates (by (vw, id)) of the cluster with boundary
    // list `boundary`, which is compacted in place.
    void select(std::vector<int32_t>& boundary, int m, std::vector<Candidate>& out) {
        if (++stamp_ == 0) {
            std::fill(cand_stamp_.begin(), cand_stamp_.end(), 0);
            stamp_ = 1;
        }
        cand_list_.clear();
        // best_: running m best distinct candidates; best_[m-1].vw is the pruning bound.
        best_.clear();
        auto offer = [&](Val vw, int32_t j) {
            for (size_t k = 0; k < best_.size(); ++k) {
                if (best_[k].j != j) continue;
                if (!(vw < best_[k].vw)) return;          // already there, not improved
                best_.erase(best_.begin() + k);           // re-insert at its new place
                break;
            }
            size_t pos = best_.size();
            while (pos > 0 && (vw < best_[pos - 1].vw || (vw == best_[pos - 1].vw && j < best_[pos - 1].j))) --pos;
            if (pos >= size_t(m)) return;
            if (best_.size() < size_t(m)) best_.push_back({});
            for (size_t k = best_.size() - 1; k > pos; --k) best_[k] = best_[k - 1];
            best_[pos] = {vw, j};
        };
        rows_.clear();
        for (size_t i = 0; i < boundary.size();) {
            const int32_t d = boundary[i];
            if (!is_boundary_[d]) { boundary[i] = boundary.back(); boundary.pop_back(); continue; }
            ++i;
            rows_.push_back({row_min_[d], d});
        }
        counters_.rows_scanned += int64_t(rows_.size());
        // Cheapest rows first, so the bound is tight for the others.
        auto rcmp = [](const Candidate& a, const Candidate& b) { return a.vw < b.vw; };
        if (rows_.size() > size_t(m)) std::nth_element(rows_.begin(), rows_.begin() + (m - 1), rows_.end(), rcmp);
        for (const Candidate& rc : rows_) {
            const int32_t d = rc.j;
            if (best_.size() == size_t(m) && best_[m - 1].vw < rc.vw) continue;   // row cannot matter
            const int32_t s = m_.check_fault_ptr[d], e = m_.check_fault_ptr[d + 1];
            const Val dpd = dp_[d];
            int got = 0;
            row_cands_.clear();
            ++counters_.rows_processed;
            for (int32_t k = s + row_first_[d]; k < e && got < m;) {
                const int32_t w = k >> 6, off = k & 63;
                uint64_t word = avail_[w] >> off;
                const int32_t n = std::min<int32_t>(64 - off, e - k);
                if (n < 64) word &= (uint64_t(1) << n) - 1;
                while (word && got < m) {
                    const int t = bits::ctz(word);
                    word &= word - 1;
                    const int32_t j = m_.check_fault[k + t];
                    const Val vw = num_.vw_add(dpd, w_vw_[j]);
                    if (cand_stamp_[j] != stamp_) {
                        cand_stamp_[j] = stamp_;
                        cand_vw_[j] = vw;
                        cand_list_.push_back(j);
                        row_cands_.push_back(j);
                    } else if (vw < cand_vw_[j]) {
                        cand_vw_[j] = vw;
                        row_cands_.push_back(j);
                    }
                    ++got;
                }
                k += n;
            }
            for (int32_t j : row_cands_) offer(cand_vw_[j], j);
        }
        counters_.candidates += int64_t(cand_list_.size());
        out.assign(best_.begin(), best_.end());
    }

    // The step's faults were absorbed: relax dp, clear their availability
    // entries, demote rows with nothing left to offer.
    void absorb(const std::vector<Candidate>& faults) {
        for (const Candidate& f : faults) {
            const int32_t j = f.j;
            for (int32_t k = m_.fault_det_ptr[j]; k < m_.fault_det_ptr[j + 1]; ++k) {
                const int32_t d = m_.fault_det[k];
                if (f.vw < dp_[d]) dp_[d] = f.vw;
            }
            for (int32_t k = m_.entry_ptr[j]; k < m_.entry_ptr[j + 1]; ++k) {
                const int32_t d = m_.entry_check[k];
                clear_avail(d, m_.entry_pos[k]);
                refresh_row_min(d);
            }
        }
        for (const Candidate& f : faults) {
            const int32_t j = f.j;
            for (int32_t k = m_.fault_det_ptr[j]; k < m_.fault_det_ptr[j + 1]; ++k) {
                const int32_t d = m_.fault_det[k];
                if (is_boundary_[d] && row_first_[d] < 0) is_boundary_[d] = 0;
            }
        }
    }

private:
    // row_min[d] = dp[d] (+) weight of the first available entry; inf when none.
    void refresh_row_min(int32_t d) {
        const int32_t f = row_first_[d];
        row_min_[d] = f < 0 ? num_.vw_inf() : num_.vw_add(dp_[d], w_vw_[m_.check_fault[m_.check_fault_ptr[d] + f]]);
    }

    // Clear entry `pos` of row `d`; advance row_first when it was that entry.
    void clear_avail(int32_t d, int32_t pos) {
        const int32_t s = m_.check_fault_ptr[d], e = m_.check_fault_ptr[d + 1];
        bits::clear(avail_.data(), s + pos);
        if (row_first_[d] != pos) return;
        int32_t next = -1;
        for (int32_t k = s + pos + 1; k < e;) {
            const int32_t w = k >> 6, off = k & 63;
            uint64_t word = avail_[w] >> off;
            const int32_t n = std::min<int32_t>(64 - off, e - k);
            if (n < 64) word &= (uint64_t(1) << n) - 1;
            if (word) { next = k + bits::ctz(word) - s; break; }
            k += n;
        }
        row_first_[d] = next;
    }

    const Model& m_;
    Num<FIXED> num_;
    int32_t W_ = 0;
    std::vector<Val> w_vw_;

    std::vector<Val> dp_;
    std::vector<uint64_t> avail_;
    std::vector<int32_t> row_first_;
    std::vector<Val> row_min_;
    std::vector<uint8_t> is_boundary_;
    Counters counters_;

    // Scratch of select().
    std::vector<uint32_t> cand_stamp_;
    uint32_t stamp_ = 0;
    std::vector<Val> cand_vw_;
    std::vector<int32_t> cand_list_, row_cands_;
    std::vector<Candidate> best_, rows_;
};

}  // namespace pge
