// batch.cpp - see batch.hpp.
#include "batch.hpp"
#include "stream.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pge {

namespace {

template <bool FIXED>
struct ThreadScratch {
    std::vector<NullVectorRecord> recs;
    std::vector<int32_t> faults;
};

struct ShotNullSpan {
    int32_t thread = -1;
    int64_t rec_start = 0, rec_count = 0, fault_start = 0, fault_count = 0;
};

template <bool FIXED>
void run_typed(const Model& model, const uint8_t* packed, int64_t shots, int64_t bytes_per_shot,
               const BatchOptions& opt, BatchResult& out) {
    const int rounds = model.total_rounds;
    const int n_obs = model.n_obs;
    const bool per_obs = opt.per_obs && GapRule{opt.gap_type}.has_per_obs();
    const bool have_threshold = !std::isnan(opt.threshold);
    const double inf = std::numeric_limits<double>::infinity();

    out.shots = shots;
    out.rounds = rounds;
    out.n_obs = n_obs;
    out.gap.assign(shots, inf);
    if (per_obs) out.gap_per_obs.assign(size_t(shots) * n_obs, inf);
    if (opt.trajectory) {
        out.trajectory.assign(size_t(shots) * rounds, inf);
        if (per_obs) out.trajectory_per_obs.assign(size_t(shots) * rounds * n_obs, inf);
    }
    out.n_null_logical.assign(shots, 0);
    out.n_null_stab.assign(shots, 0);
    out.n_null_logical_obs.assign(size_t(shots) * n_obs, 0);
    if (have_threshold) out.termination_round.assign(shots, -1);
    out.stuck.assign(shots, 0);
    if (opt.stats) {
        out.n_steps.assign(shots, 0);
        out.n_clusters.assign(shots, 0);
        out.n_valid_clusters.assign(shots, 0);
        out.max_cluster_dets.assign(shots, 0);
        out.max_cluster_faults.assign(shots, 0);
        out.max_total_rows.assign(shots, 0);
        out.first_round_le.assign(shots, -1);
        out.max_growing.assign(shots, 0);
        out.n_rows_scanned.assign(shots, 0);
        out.n_rows_processed.assign(shots, 0);
        out.n_candidates.assign(shots, 0);
    }

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = opt.threads > 0 ? opt.threads : omp_get_max_threads();
#endif
    std::vector<ThreadScratch<FIXED>> scratch(n_threads);
    std::vector<ShotNullSpan> spans(opt.null_vectors ? shots : 0);

#pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        Engine<FIXED> eng(model, opt.over_grow_step, opt.bits_per_step, opt.null_vectors != 0,
                          opt.null_vectors == 1);
        std::vector<double> obs_buf(std::max(n_obs, 1));
        std::vector<int64_t> obs_cnt(std::max(n_obs, 1));
        std::vector<uint8_t> word(std::max<int64_t>(bytes_per_shot, 1));   // one round's word
        ThreadScratch<FIXED>& sc = scratch[tid];

        const GapRule rule{opt.gap_type, opt.aggregate, opt.normalize};
        auto block_gap = [&]() -> double { return rule.block(eng); };
        auto obs_gaps = [&]() { rule.per_obs(eng, obs_buf.data()); };

#pragma omp for schedule(dynamic, 16)
        for (int64_t s = 0; s < shots; ++s) {
            const uint8_t* shot = packed + s * bytes_per_shot;
            eng.begin_shot();
            double g = inf;
            int32_t term = -1;
            bool stopped = false;
            for (int r = 0; r < rounds; ++r) {
                if (!stopped) {
                    model.round_word(shot, r, word.data());
                    eng.feed_round(r, word.data());
                    if (eng.run_to_idle() == StepStatus::Stuck) { out.stuck[s] = 1; }
                    g = block_gap();
                    if (per_obs) obs_gaps();
                    if (have_threshold && term < 0 && g < opt.threshold) {
                        term = r;
                        if (opt.early_stop) stopped = true;
                    }
                }
                if (opt.trajectory) {
                    out.trajectory[size_t(s) * rounds + r] = g;
                    if (per_obs)
                        for (int l = 0; l < n_obs; ++l)
                            out.trajectory_per_obs[(size_t(s) * rounds + r) * n_obs + l] = obs_buf[l];
                }
                if (eng.stuck()) break;
            }
            if (rounds == 0) { g = block_gap(); if (per_obs) obs_gaps(); }
            out.gap[s] = g;
            if (per_obs)
                for (int l = 0; l < n_obs; ++l) out.gap_per_obs[size_t(s) * n_obs + l] = obs_buf[l];
            if (have_threshold) out.termination_round[s] = term;
            int64_t nl, ns;
            eng.null_counts(nl, ns, obs_cnt.data());
            out.n_null_logical[s] = nl;
            out.n_null_stab[s] = ns;
            for (int l = 0; l < n_obs; ++l) out.n_null_logical_obs[size_t(s) * n_obs + l] = obs_cnt[l];
            if (opt.stats) {
                const ShotStats st = eng.stats();
                out.n_steps[s] = st.n_grow_one_step;
                out.n_clusters[s] = st.n_total_clusters;
                out.n_valid_clusters[s] = st.n_active_valid_clusters;
                out.max_cluster_dets[s] = st.max_cluster_check_nodes;
                out.max_cluster_faults[s] = st.max_cluster_fault_nodes;
                out.max_total_rows[s] = st.max_total_rref_rows;
                out.first_round_le[s] = st.first_round_logical_error_anywhere;
                out.max_growing[s] = st.max_growing;
                out.n_rows_scanned[s] = st.n_boundary_rows_scanned;
                out.n_rows_processed[s] = st.n_rows_processed;
                out.n_candidates[s] = st.n_candidates;
            }
            if (opt.null_vectors) {
                ShotNullSpan& sp = spans[s];
                sp.thread = tid;
                sp.rec_start = int64_t(sc.recs.size());
                sp.fault_start = int64_t(sc.faults.size());
                const auto& recs = eng.null_records();
                const auto& fl = eng.null_faults();
                sc.recs.insert(sc.recs.end(), recs.begin(), recs.end());
                sc.faults.insert(sc.faults.end(), fl.begin(), fl.end());
                sp.rec_count = int64_t(recs.size());
                sp.fault_count = int64_t(fl.size());
            }
        }
    }

    if (opt.null_vectors) {
        out.nv_shot_ptr.assign(shots + 1, 0);
        int64_t total_recs = 0, total_faults = 0;
        for (int64_t s = 0; s < shots; ++s) {
            out.nv_shot_ptr[s] = total_recs;
            total_recs += spans[s].rec_count;
            total_faults += spans[s].fault_count;
        }
        out.nv_shot_ptr[shots] = total_recs;
        out.nv_cluster.resize(total_recs);
        out.nv_round.resize(total_recs);
        out.nv_n_faults.resize(total_recs);
        out.nv_flip.resize(total_recs);
        out.nv_weight.resize(total_recs);
        out.nv_fault_ptr.assign(total_recs + 1, 0);
        out.nv_fault.resize(total_faults);
        int64_t ri = 0, fi = 0;
        for (int64_t s = 0; s < shots; ++s) {
            const ShotNullSpan& sp = spans[s];
            const auto& sc = scratch[sp.thread];
            for (int64_t k = 0; k < sp.rec_count; ++k, ++ri) {
                const NullVectorRecord& rec = sc.recs[sp.rec_start + k];
                out.nv_cluster[ri] = rec.cluster;
                out.nv_round[ri] = rec.round;
                out.nv_n_faults[ri] = rec.n_faults;
                out.nv_flip[ri] = rec.flip_mask;
                out.nv_weight[ri] = rec.weight;
                out.nv_fault_ptr[ri] = fi;
                fi += rec.n_faults;
            }
            std::copy(sc.faults.begin() + sp.fault_start, sc.faults.begin() + sp.fault_start + sp.fault_count,
                      out.nv_fault.begin() + (fi - sp.fault_count));
        }
        out.nv_fault_ptr[total_recs] = fi;
    }
}

}  // namespace

namespace {

template <bool FIXED>
void schedule_typed(const Model& model, const uint8_t* packed, int64_t shots, int64_t bytes_per_shot,
                    const ScheduleOptions& opt, ScheduleResult& out) {
    const int R = model.total_rounds;
    const int n_obs = model.n_obs;
    const GapRule rule{opt.gap_type, opt.aggregate, opt.normalize};
    const bool per_obs = rule.has_per_obs();
    const double inf = std::numeric_limits<double>::infinity();

    out.shots = shots;
    out.n_obs = n_obs;
    out.gap.assign(shots, inf);
    if (per_obs) out.gap_per_obs.assign(size_t(shots) * n_obs, inf);
    out.rejected.assign(shots, 0);
    out.stuck.assign(shots, 0);
    out.decided.assign(shots, 0);
    out.decision_round.assign(shots, -1);
    out.rounds_fed.assign(shots, 0);
    out.end_step.assign(shots, 0);
    out.after_last.assign(shots, 0);
    out.n_steps.assign(shots, 0);
    out.first_round_le.assign(shots, -1);
    out.n_null_logical.assign(shots, 0);

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = opt.threads > 0 ? opt.threads : omp_get_max_threads();
#endif
#pragma omp parallel num_threads(n_threads)
    {
        Stream<FIXED> st(model, opt.over_grow_step, opt.bits_per_step, rule, opt.threshold);
        std::vector<uint8_t> word(std::max<int64_t>(bytes_per_shot, 1));
        std::vector<int64_t> cnt(std::max(n_obs, 1));
#pragma omp for schedule(dynamic, 16)
        for (int64_t s = 0; s < shots; ++s) {
            const uint8_t* shot = packed + s * bytes_per_shot;
            st.begin();
            int64_t t = 0;
            int r = 0;
            for (;;) {
                while (r < R && opt.arrival[r] <= t) {
                    model.round_word(shot, r, word.data());
                    st.feed_round(word.data(), size_t(model.round_word_bytes(r)));
                    ++r;
                }
                const int64_t before = st.n_steps();
                const StreamStatus status = st.step(1);
                t += st.n_steps() - before;
                if (status == StreamStatus::Decided || status == StreamStatus::Stuck) break;
                if (status == StreamStatus::Idle) {
                    if (r == R) break;
                    t = std::max(t, opt.arrival[r]);   // wait for the next arrival
                }
            }
            out.gap[s] = st.gap();
            if (per_obs) st.gap_per_obs(out.gap_per_obs.data() + size_t(s) * n_obs);
            out.rejected[s] = st.rejected();
            out.stuck[s] = st.stuck();
            out.decided[s] = st.decided();
            out.decision_round[s] = st.decided() ? st.decision_round() : -1;
            out.rounds_fed[s] = r;
            out.end_step[s] = t;
            out.after_last[s] = t - opt.arrival[R - 1];
            out.n_steps[s] = st.n_steps();
            out.first_round_le[s] = st.first_round_le();
            int64_t nl = 0, ns = 0;
            st.engine().null_counts(nl, ns, cnt.data());
            out.n_null_logical[s] = nl;
        }
    }
}

}  // namespace

ScheduleResult simulate_schedule(const Model& model, const uint8_t* packed, int64_t shots,
                                 int64_t bytes_per_shot, const ScheduleOptions& opt) {
    if (bytes_per_shot < (model.n_det + 7) / 8)
        throw std::invalid_argument("bytes_per_shot is smaller than ceil(n_det / 8)");
    if (int(opt.arrival.size()) != model.total_rounds)
        throw std::invalid_argument("arrival needs one entry per round");
    for (size_t r = 1; r < opt.arrival.size(); ++r)
        if (opt.arrival[r] < opt.arrival[r - 1]) throw std::invalid_argument("arrival must be non-decreasing");
    if (model.total_rounds == 0) throw std::invalid_argument("model has no rounds");
    ScheduleResult out;
    if (model.quant.quantized()) schedule_typed<true>(model, packed, shots, bytes_per_shot, opt, out);
    else schedule_typed<false>(model, packed, shots, bytes_per_shot, opt, out);
    return out;
}

BatchResult run_batch(const Model& model, const uint8_t* packed, int64_t shots, int64_t bytes_per_shot,
                      const BatchOptions& opt) {
    if (bytes_per_shot < (model.n_det + 7) / 8)
        throw std::invalid_argument("bytes_per_shot is smaller than ceil(n_det / 8)");
    BatchResult out;
    if (model.quant.quantized()) run_typed<true>(model, packed, shots, bytes_per_shot, opt, out);
    else run_typed<false>(model, packed, shots, bytes_per_shot, opt, out);
    return out;
}

}  // namespace pge
