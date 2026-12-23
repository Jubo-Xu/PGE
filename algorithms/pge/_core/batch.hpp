// batch.hpp - run many shots through the engine (OpenMP over shots) and pack
// the requested outputs into flat arrays.
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "engine.hpp"
#include "model.hpp"

namespace pge {

enum class GapType : int {
    Binary = 0,
    PriorWeight = 1,
    FaultPriorWeight = 2,
    FaultVirtualWeight = 3,
    NumCheck = 4,
    NumFault = 5,
};

// How the engine's state is read as a gap (shared by the batch and stream
// drivers).  aggregate: 0 min, 1 max, 2 sum.
struct GapRule {
    GapType gap_type = GapType::PriorWeight;
    int aggregate = 0;
    bool normalize = false;

    bool has_per_obs() const { return gap_type == GapType::Binary || gap_type == GapType::PriorWeight; }

    template <bool FIXED>
    double block(const Engine<FIXED>& eng) const {
        switch (gap_type) {
            case GapType::Binary: return eng.gap_binary();
            case GapType::PriorWeight: return eng.gap_prior_weight(aggregate, normalize);
            case GapType::FaultPriorWeight: return eng.gap_simple(0, aggregate);
            case GapType::FaultVirtualWeight: return eng.gap_simple(1, aggregate);
            case GapType::NumCheck: return eng.gap_simple(2, aggregate);
            default: return eng.gap_simple(3, aggregate);
        }
    }
    template <bool FIXED>
    void per_obs(const Engine<FIXED>& eng, double* out) const {
        if (gap_type == GapType::Binary) eng.gap_binary_per_obs(out);
        else eng.gap_prior_weight_per_obs(aggregate, normalize, out);
    }
};

struct BatchOptions {
    int over_grow_step = 0;
    int bits_per_step = 1;
    GapType gap_type = GapType::PriorWeight;
    int aggregate = 0;            // 0 min, 1 max, 2 sum
    bool normalize = false;
    bool trajectory = false;      // per-round snapshots of the gap (and per-obs gaps)
    bool per_obs = true;          // per-observable gaps (binary / prior weight only)
    bool stats = false;           // per-shot statistics
    int null_vectors = 0;         // 0 none, 1 logical-flipping only, 2 all
    double threshold = std::numeric_limits<double>::quiet_NaN();  // termination round when set
    bool early_stop = false;      // stop feeding rounds once gap < threshold
    int threads = 0;              // 0 = OpenMP default
};

struct BatchResult {
    int64_t shots = 0, rounds = 0, n_obs = 0;
    std::vector<double> gap;                 // [shots]
    std::vector<double> gap_per_obs;         // [shots * n_obs] (empty unless per_obs applies)
    std::vector<double> trajectory;          // [shots * rounds]
    std::vector<double> trajectory_per_obs;  // [shots * rounds * n_obs]
    std::vector<int64_t> n_null_logical;     // [shots]
    std::vector<int64_t> n_null_stab;        // [shots]
    std::vector<int64_t> n_null_logical_obs; // [shots * n_obs]
    std::vector<int32_t> termination_round;  // [shots], -1 = never below threshold (threshold given)
    std::vector<uint8_t> stuck;              // [shots]
    // stats
    std::vector<int64_t> n_steps, n_clusters, n_valid_clusters, max_cluster_dets, max_cluster_faults,
        max_total_rows, first_round_le, max_growing, n_rows_scanned, n_rows_processed, n_candidates;
    // null vectors (CSR over shots, then over records)
    std::vector<int64_t> nv_shot_ptr;        // [shots + 1] into the record arrays
    std::vector<int32_t> nv_cluster, nv_round, nv_n_faults;
    std::vector<uint64_t> nv_flip;
    std::vector<double> nv_weight;
    std::vector<int64_t> nv_fault_ptr;       // [records + 1] into nv_fault
    std::vector<int32_t> nv_fault;
};

// `packed`: shots x bytes_per_shot, bit-packed detectors (stim b8).
BatchResult run_batch(const Model& model, const uint8_t* packed, int64_t shots, int64_t bytes_per_shot,
                      const BatchOptions& opt);

// Arrival-schedule simulation (software twin of the hardware's pge_batch).
// Time is counted in growth steps; round r arrives at `arrival[r]` and every
// arrived round is fed before each step; an idle engine jumps to the next
// arrival; a shot ends at the decision (gap < threshold or stuck) or when idle
// after the last round.  Shots are independent, each starting at time 0.
struct ScheduleOptions {
    int over_grow_step = 0;
    int bits_per_step = 1;
    GapType gap_type = GapType::Binary;
    int aggregate = 0;
    bool normalize = false;
    double threshold = std::numeric_limits<double>::quiet_NaN();  // NaN: run to the end
    std::vector<int64_t> arrival;  // [total_rounds], non-decreasing, in steps
    int threads = 0;
};

struct ScheduleResult {
    int64_t shots = 0, n_obs = 0;
    std::vector<double> gap;               // [shots] gap at the end
    std::vector<double> gap_per_obs;       // [shots * n_obs] (binary / prior weight)
    std::vector<uint8_t> rejected;         // [shots] hardware N_L > 0 (or stuck) at the end
    std::vector<uint8_t> stuck;            // [shots]
    std::vector<uint8_t> decided;          // [shots] ended by the threshold
    std::vector<int32_t> decision_round;   // [shots] rounds fed when decided (-1 = not decided)
    std::vector<int32_t> rounds_fed;       // [shots] rounds fed at the end
    std::vector<int64_t> end_step;         // [shots] time at the end (decision or idle after the last round)
    std::vector<int64_t> after_last;       // [shots] end_step - arrival[last round] (negative = early)
    std::vector<int64_t> n_steps;          // [shots] growth steps done
    std::vector<int32_t> first_round_le;   // [shots]
    std::vector<int64_t> n_null_logical;   // [shots]
};

ScheduleResult simulate_schedule(const Model& model, const uint8_t* packed, int64_t shots,
                                 int64_t bytes_per_shot, const ScheduleOptions& opt);

}  // namespace pge
