// engine.hpp - streaming cluster growth with early decision; one Engine per shot.
//
// Owns the clusters, their schedule (seed, grow, merge, pause, over-grow) and
// the gap / statistics reporting.  Rref does the GF(2) RREF, Frontier the
// candidate selection, Num the number policy (fixed point or double).
// Golden model: pge_jit/clustering_jit_hardware.py + incremental_rref_hardware.py,
// reproduced shot for shot (global detector-indexed RREF, owners relabelled at
// merge, growth in passes over the growable clusters in creation order).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "frontier.hpp"
#include "model.hpp"
#include "quant.hpp"
#include "rref.hpp"

namespace pge {

enum class StepStatus : int {
    Stepped = 0,   // one growth step was performed
    Idle = 1,      // nothing to grow until the next round arrives (or the shot is over)
    Stuck = 2,     // a cluster can never become valid: the syndrome is inconsistent with the model
};

// Per-shot statistics (names as the golden model's get_shot_stats).
struct ShotStats {
    int64_t n_grow_one_step = 0;
    int64_t n_total_clusters = 0;
    int64_t n_active_valid_clusters = 0;
    int64_t n_total_logical_errors = 0;        // over the active+valid clusters
    int64_t n_clusters_with_logical_error = 0;
    int64_t max_cluster_check_nodes = 0;
    int64_t max_cluster_fault_nodes = 0;
    int64_t max_total_rref_rows = 0;           // peak sum of rows over the active clusters
    int64_t first_round_logical_error_anywhere = -1;
    int64_t max_growing = 0;                   // peak size of a pass snapshot
    int64_t n_boundary_rows_scanned = 0;       // boundary rows looked at in selection
    int64_t n_rows_processed = 0;              // rows whose entries were read
    int64_t n_candidates = 0;                  // distinct candidates collected
};

// One null-space basis vector, as recorded when null_vectors is requested.
struct NullVectorRecord {
    int32_t cluster;         // id of the cluster that produced it
    int32_t round;           // current round when it was produced
    uint64_t flip_mask;      // observables it flips (0 = stabiliser)
    double weight;           // prior weight in nats
    int32_t n_faults;        // number of fault ids appended to the fault list
};

template <bool FIXED>
class Engine {
public:
    using Val = typename Num<FIXED>::Val;
    using Candidate = typename Frontier<FIXED>::Candidate;

    struct Cluster {
        bool active = true;
        bool valid = false;
        bool paused = false;
        int32_t unblock_round = -1;
        int32_t overgrow_budget = -1;
        int32_t seed = -1;
        int32_t n_faults = 0;
        int32_t lo_word = 0, hi_word = -1;     // word span of the rows
        Val min_gap{};
        Val absorbed_weight_sum{};
        Val absorbed_max_vw{};
        int64_t n_logical_errors = 0;
        int64_t n_stabilizers = 0;
        int32_t first_round_le = -1;
        std::vector<int32_t> dets;             // rows owned (detectors)
        std::vector<int32_t> boundary;         // boundary detectors (lazy: entries may be stale)
        std::vector<int32_t> faults;           // absorbed fault ids, in order (record_faults only)
        std::vector<Val> min_gap_obs;
        std::vector<int64_t> n_le_obs;
    };

    // record_faults keeps every cluster's absorbed fault ids (inspection only).
    Engine(const Model& model, int over_grow_step, int bits_per_step,
           bool record_null = false, bool record_logical_only = true, bool record_faults = false)
        : m_(model), num_(model.quant), rref_(model, num_), frontier_(model, num_),
          over_grow_(over_grow_step), bps_(bits_per_step),
          record_null_(record_null), record_logical_only_(record_logical_only),
          record_faults_(record_faults) {
        if (bps_ < 1) throw std::invalid_argument("bits_per_step must be >= 1");
        if (over_grow_ < 0) throw std::invalid_argument("over_grow_step must be >= 0");
        W_ = m_.n_det;
        n_obs_ = m_.n_obs;
        owner_det_.assign(W_, -1);
        syn_.assign(W_, 0);
        pause_bucket_.assign(std::max<int32_t>(m_.total_rounds, 1), {});
        clusters_.reserve(64);
    }

    const Model& model() const { return m_; }
    int total_rounds() const { return m_.total_rounds; }
    int current_round() const { return current_round_; }
    bool stuck() const { return stuck_; }
    int n_obs() const { return n_obs_; }

    // ---------------------------------------------------------------- shot
    // Start a shot; the syndrome arrives round by round (feed_round).
    void begin_shot() {
        rref_.reset();
        frontier_.reset();
        std::fill(syn_.begin(), syn_.end(), 0);
        std::fill(owner_det_.begin(), owner_det_.end(), -1);
        for (auto& bucket : pause_bucket_) bucket.clear();
        clusters_.clear();
        pass_.clear();
        pass_pos_ = 0;
        current_round_ = -1;
        stuck_ = false;
        le_round_ = -1;
        le_mask_ = 0;
        total_rows_ = 0;
        stats_ = ShotStats{};
        null_records_.clear();
        null_faults_.clear();
    }

    // Round k arrives (in order) with its word: bit i = detector
    // model.round_det[round_det_ptr[k] + i].  Wakes the clusters paused until k,
    // fires the detectors, seeds every fired unowned one; grows nothing.
    void feed_round(int k, const uint8_t* word) {
        if (k != current_round_ + 1) throw std::invalid_argument("feed_round: rounds arrive in order");
        if (k >= m_.total_rounds) throw std::invalid_argument("feed_round: round beyond total_rounds");
        for (int32_t id : pause_bucket_[k]) {
            Cluster& c = clusters_[id];
            if (c.paused && c.unblock_round == k) c.paused = false;
        }
        pause_bucket_[k].clear();
        const int32_t p0 = m_.round_det_ptr[k], p1 = m_.round_det_ptr[k + 1];
        for (int32_t p = p0; p < p1; ++p) {
            const int32_t i = p - p0;
            if (!((word[i >> 3] >> (i & 7)) & 1)) continue;
            const int32_t d = m_.round_det[p];
            syn_[d] = 1;
            rref_.fire(d);
        }
        for (int32_t p = p0; p < p1; ++p) {
            const int32_t d = m_.round_det[p];
            if (syn_[d] && owner_det_[d] < 0) seed(d);
        }
        current_round_ = k;
        pass_.clear();
        pass_pos_ = 0;
    }

    // One growth step: passes over a snapshot of the growable clusters in
    // creation order, repeated until the snapshot is empty.
    StepStatus step() {
        if (stuck_) return StepStatus::Stuck;
        for (;;) {
            while (pass_pos_ < pass_.size()) {
                const int32_t id = pass_[pass_pos_++];
                Cluster& c = clusters_[id];
                if (c.active && !c.paused && !c.valid) {
                    grow_one_step(id);
                    return stuck_ ? StepStatus::Stuck : StepStatus::Stepped;
                }
            }
            pass_.clear();
            pass_pos_ = 0;
            for (int32_t id = 0; id < int32_t(clusters_.size()); ++id) {
                const Cluster& c = clusters_[id];
                if (c.active && !c.paused && !c.valid) pass_.push_back(id);
            }
            if (pass_.empty()) return StepStatus::Idle;
            stats_.max_growing = std::max<int64_t>(stats_.max_growing, int64_t(pass_.size()));
        }
    }

    // Grow until idle (the golden model's pacing after a feed_round).
    StepStatus run_to_idle() {
        for (;;) {
            const StepStatus s = step();
            if (s != StepStatus::Stepped) return s;
        }
    }

    // ---------------------------------------------------------------- gaps
    // Hardware GapCheck rule: -inf from the round of the first logical-flipping
    // null vector, sticky; stuck = reject.  Same reject set as pge_jit's
    // valid-cluster rule, decided earlier.
    bool rejected() const { return stuck_ || le_round_ >= 0; }
    int first_round_le() const { return le_round_; }

    double gap_binary() const {
        return rejected() ? -std::numeric_limits<double>::infinity()
                          : std::numeric_limits<double>::infinity();
    }

    // Block prior-weight gap (nats) over the active+valid clusters; aggregate
    // 0 min, 1 max, 2 sum; normalize divides by sqrt(logical null vectors).
    double gap_prior_weight(int aggregate, bool normalize) const {
        bool any = false;
        Val acc{};
        int64_t n_total = 0;
        for (const Cluster& c : clusters_) {
            if (!(c.active && c.valid && c.n_logical_errors > 0)) continue;
            acc = any ? fold(acc, c.min_gap, aggregate) : c.min_gap;
            any = true;
            n_total += c.n_logical_errors;
        }
        if (!any) return std::numeric_limits<double>::infinity();
        double g = num_.gap_to_float(acc);
        if (normalize && std::isfinite(g) && n_total > 0) g /= std::sqrt(double(n_total));
        return g;
    }

    // Per-observable gaps (prior weight) into out[n_obs].
    void gap_prior_weight_per_obs(int aggregate, bool normalize, double* out) const {
        for (int l = 0; l < n_obs_; ++l) {
            bool any = false;
            Val acc{};
            int64_t n_l = 0;
            for (const Cluster& c : clusters_) {
                if (!(c.active && c.valid && c.n_le_obs[l] > 0)) continue;
                acc = any ? fold(acc, c.min_gap_obs[l], aggregate) : c.min_gap_obs[l];
                any = true;
                n_l += c.n_le_obs[l];
            }
            double g = any ? num_.gap_to_float(acc) : std::numeric_limits<double>::infinity();
            if (normalize && std::isfinite(g) && n_l > 0) g /= std::sqrt(double(n_l));
            out[l] = g;
        }
    }

    // Per-observable binary gaps from the sticky flip mask (hardware LE_mask).
    void gap_binary_per_obs(double* out) const {
        for (int l = 0; l < n_obs_; ++l)
            out[l] = (stuck_ || ((le_mask_ >> l) & 1)) ? -std::numeric_limits<double>::infinity()
                                                       : std::numeric_limits<double>::infinity();
    }

    // Simple gaps of the golden model: 1 / aggregate(raw) over valid clusters.
    // kind: 0 fault_prior_weight, 1 fault_virtual_weight, 2 num_check, 3 num_fault.
    double gap_simple(int kind, int aggregate) const {
        bool any = false;
        double acc = 0.0;
        for (const Cluster& c : clusters_) {
            if (!(c.active && c.valid)) continue;
            double raw;
            switch (kind) {
                case 0: raw = num_.gap_to_float(c.absorbed_weight_sum); break;
                case 1: raw = num_.vw_to_float(c.absorbed_max_vw); break;
                case 2: raw = double(c.dets.size()); break;
                default: raw = double(c.n_faults); break;
            }
            if (!any) acc = raw;
            else if (aggregate == 0) acc = std::min(acc, raw);
            else if (aggregate == 1) acc = std::max(acc, raw);
            else acc += raw;
            any = true;
        }
        if (!any || acc == std::numeric_limits<double>::infinity() || acc <= 0.0)
            return std::numeric_limits<double>::infinity();
        return 1.0 / acc;
    }

    // Null-basis counts over the active+valid clusters.
    void null_counts(int64_t& n_logical, int64_t& n_stab, int64_t* n_le_obs) const {
        n_logical = 0;
        n_stab = 0;
        for (int l = 0; l < n_obs_; ++l) n_le_obs[l] = 0;
        // Every active cluster, valid or still growing: a null vector found stays found
        // (an early-stopped shot ends mid-growth; without early stop all end valid).
        for (const Cluster& c : clusters_) {
            if (!c.active) continue;
            n_logical += c.n_logical_errors;
            n_stab += c.n_stabilizers;
            for (int l = 0; l < n_obs_; ++l) n_le_obs[l] += c.n_le_obs[l];
        }
    }

    // Statistics of the shot so far.
    ShotStats stats() const {
        ShotStats s = stats_;
        const auto& fc = frontier_.counters();
        s.n_boundary_rows_scanned = fc.rows_scanned;
        s.n_rows_processed = fc.rows_processed;
        s.n_candidates = fc.candidates;
        s.n_total_clusters = int64_t(clusters_.size());
        for (const Cluster& c : clusters_) {
            if (c.active && c.valid) {
                ++s.n_active_valid_clusters;
                s.n_total_logical_errors += c.n_logical_errors;
                if (c.n_logical_errors > 0) ++s.n_clusters_with_logical_error;
            }
            s.max_cluster_check_nodes = std::max<int64_t>(s.max_cluster_check_nodes, int64_t(c.dets.size()));
            s.max_cluster_fault_nodes = std::max<int64_t>(s.max_cluster_fault_nodes, c.n_faults);
            if (c.first_round_le >= 0 &&
                (s.first_round_logical_error_anywhere < 0 || c.first_round_le < s.first_round_logical_error_anywhere))
                s.first_round_logical_error_anywhere = c.first_round_le;
        }
        return s;
    }

    const std::vector<NullVectorRecord>& null_records() const { return null_records_; }
    const std::vector<int32_t>& null_faults() const { return null_faults_; }
    const std::vector<Cluster>& clusters() const { return clusters_; }
    // Inspection: owning cluster id per detector (-1 = none), live boundary test.
    const std::vector<int32_t>& owners() const { return owner_det_; }
    bool is_boundary(int32_t d) const { return frontier_.is_boundary(d); }
    const Num<FIXED>& num() const { return num_; }

private:
    Val fold(Val a, Val b, int aggregate) const {
        if (aggregate == 0) return std::min(a, b);
        if (aggregate == 1) return std::max(a, b);
        return num_.gap_add(a, b);
    }

    // RREF rows of a cluster: all its detectors once it holds a fault, else none.
    int64_t rows_of(const Cluster& c) const { return c.n_faults > 0 ? int64_t(c.dets.size()) : 0; }

    void seed(int32_t d) {
        const int32_t id = int32_t(clusters_.size());
        clusters_.emplace_back();
        Cluster& c = clusters_.back();
        c.seed = d;
        c.min_gap = num_.gap_inf();
        c.min_gap_obs.assign(n_obs_, num_.gap_inf());
        c.n_le_obs.assign(n_obs_, 0);
        c.dets.push_back(d);
        c.boundary.push_back(d);
        c.lo_word = c.hi_word = d >> 6;
        owner_det_[d] = id;
        frontier_.seed(d);
    }

    // Structural merge: `others` (creation-id ascending) into `id`.
    void merge_into(int32_t id, const std::vector<int32_t>& others) {
        Cluster& c = clusters_[id];
        for (int32_t oid : others) {
            Cluster& o = clusters_[oid];
            total_rows_ -= rows_of(o);
            total_rows_ -= rows_of(c);
            for (int32_t d : o.dets) owner_det_[d] = id;
            c.dets.insert(c.dets.end(), o.dets.begin(), o.dets.end());
            c.boundary.insert(c.boundary.end(), o.boundary.begin(), o.boundary.end());
            c.lo_word = std::min(c.lo_word, o.lo_word);
            c.hi_word = std::max(c.hi_word, o.hi_word);
            c.n_faults += o.n_faults;
            c.min_gap = std::min(c.min_gap, o.min_gap);
            c.absorbed_weight_sum = num_.gap_add(c.absorbed_weight_sum, o.absorbed_weight_sum);
            c.absorbed_max_vw = std::max(c.absorbed_max_vw, o.absorbed_max_vw);
            c.n_logical_errors += o.n_logical_errors;
            c.n_stabilizers += o.n_stabilizers;
            for (int l = 0; l < n_obs_; ++l) {
                c.min_gap_obs[l] = std::min(c.min_gap_obs[l], o.min_gap_obs[l]);
                c.n_le_obs[l] += o.n_le_obs[l];
            }
            if (o.first_round_le >= 0 && (c.first_round_le < 0 || o.first_round_le < c.first_round_le))
                c.first_round_le = o.first_round_le;
            o.active = false;
            o.dets.clear();
            o.boundary.clear();
            if (record_faults_) {
                c.faults.insert(c.faults.end(), o.faults.begin(), o.faults.end());
                o.faults.clear();
            }
            total_rows_ += rows_of(c);
        }
    }

    void grow_one_step(int32_t id) {
        ++stats_.n_grow_one_step;
        Cluster* c = &clusters_[id];
        frontier_.select(c->boundary, bps_, selected_);

        // Candidates needing an unarrived round pause the cluster until the
        // latest such round; the others are absorbed and may merge clusters.
        absorb_.clear();
        merge_set_.clear();
        int32_t pause_round = -1;
        for (const Candidate& cand : selected_) {
            const int32_t j = cand.j;
            if (m_.ready_round[j] > current_round_) {
                pause_round = std::max(pause_round, m_.ready_round[j]);
                continue;
            }
            for (int32_t k = m_.fault_det_ptr[j]; k < m_.fault_det_ptr[j + 1]; ++k) {
                const int32_t o = owner_det_[m_.fault_det[k]];
                if (o >= 0 && o != id && std::find(merge_set_.begin(), merge_set_.end(), o) == merge_set_.end())
                    merge_set_.push_back(o);
            }
            absorb_.push_back(cand);
        }
        for (int32_t o : merge_set_) {
            const Cluster& oc = clusters_[o];
            if (oc.paused && oc.unblock_round > pause_round) pause_round = oc.unblock_round;
        }

        if (selected_.empty() && pause_round < 0 && !c->paused && !rref_.syndrome_valid(c->dets)) {
            stuck_ = true;
            return;
        }

        if (!merge_set_.empty()) {
            std::sort(merge_set_.begin(), merge_set_.end());
            merge_into(id, merge_set_);
            c = &clusters_[id];
        }
        const int64_t pre_n_le = c->n_logical_errors;
        if (!absorb_.empty()) add_faults(id, absorb_);
        c = &clusters_[id];
        if (c->n_logical_errors > pre_n_le) {
            if (c->first_round_le < 0) c->first_round_le = current_round_;
            if (le_round_ < 0) le_round_ = current_round_;
        }

        if (pause_round >= 0) {
            c->paused = true;
            c->unblock_round = pause_round;
            pause_bucket_[pause_round].push_back(id);
        }

        const bool neutral = rref_.syndrome_valid(c->dets);
        if (!neutral) c->overgrow_budget = -1;
        else if (c->overgrow_budget < 0) c->overgrow_budget = over_grow_;
        else if (c->overgrow_budget > 0) --c->overgrow_budget;
        c->valid = (c->overgrow_budget == 0);
        stats_.max_total_rref_rows = std::max(stats_.max_total_rref_rows, total_rows_);
    }

    // Absorb the step's faults into cluster `id` in selection order: detectors
    // join, columns are classified, one fused row sweep, frontier updated.
    void add_faults(int32_t id, const std::vector<Candidate>& faults) {
        Cluster& c = clusters_[id];
        total_rows_ -= rows_of(c);
        for (const Candidate& f : faults) {
            const int32_t j = f.j;
            for (int32_t k = m_.fault_det_ptr[j]; k < m_.fault_det_ptr[j + 1]; ++k) {
                const int32_t d = m_.fault_det[k];
                if (owner_det_[d] != id) {
                    owner_det_[d] = id;
                    c.dets.push_back(d);
                    c.boundary.push_back(d);
                    frontier_.enter(d);
                    c.lo_word = std::min(c.lo_word, d >> 6);
                    c.hi_word = std::max(c.hi_word, d >> 6);
                }
            }
        }
        const int32_t lo = c.lo_word, hi = c.hi_word;

        rref_.begin_step(int(faults.size()));
        std::vector<int32_t>* fault_list = record_null_ ? &null_faults_ : nullptr;
        for (const Candidate& f : faults) {
            const size_t start = null_faults_.size();
            const auto col = rref_.add_column(f.j, lo, hi, fault_list, record_logical_only_);
            if (col.independent) continue;
            if (col.flip != 0) {
                if (col.gap < c.min_gap) c.min_gap = col.gap;
                ++c.n_logical_errors;
                for (int l = 0; l < n_obs_; ++l) {
                    if (!((col.flip >> l) & 1)) continue;
                    if (col.gap < c.min_gap_obs[l]) c.min_gap_obs[l] = col.gap;
                    ++c.n_le_obs[l];
                    le_mask_ |= uint64_t(1) << l;
                }
            } else {
                ++c.n_stabilizers;
            }
            if (null_faults_.size() > start)
                null_records_.push_back({id, current_round_, col.flip, num_.gap_to_float(col.gap),
                                         int32_t(null_faults_.size() - start)});
        }
        rref_.apply(c.dets, lo, hi);

        for (const Candidate& f : faults) {
            ++c.n_faults;
            c.absorbed_weight_sum = num_.gap_add(c.absorbed_weight_sum, rref_.weight(f.j));
            if (f.vw > c.absorbed_max_vw) c.absorbed_max_vw = f.vw;
            if (record_faults_) c.faults.push_back(f.j);
        }
        frontier_.absorb(faults);
        total_rows_ += rows_of(c);
    }

    const Model& m_;
    Num<FIXED> num_;
    Rref<FIXED> rref_;
    Frontier<FIXED> frontier_;
    int over_grow_, bps_;
    bool record_null_, record_logical_only_, record_faults_;
    int32_t W_ = 0, n_obs_ = 0;

    std::vector<int32_t> owner_det_;
    std::vector<uint8_t> syn_;
    std::vector<Cluster> clusters_;
    std::vector<std::vector<int32_t>> pause_bucket_;
    std::vector<int32_t> pass_;
    size_t pass_pos_ = 0;
    int current_round_ = -1;
    bool stuck_ = false;
    int32_t le_round_ = -1;    // round of the first logical-flipping null vector, -1 = none yet
    uint64_t le_mask_ = 0;     // observables flipped by any null vector so far (hardware LE_mask)
    int64_t total_rows_ = 0;
    ShotStats stats_;

    std::vector<Candidate> selected_, absorb_;
    std::vector<int32_t> merge_set_;
    std::vector<NullVectorRecord> null_records_;
    std::vector<int32_t> null_faults_;
};

}  // namespace pge
