// stream.hpp - one shot at a time, the caller owns the clock: Engine + GapRule
// + threshold.  begin(), feed_round(word) per arriving round, step(budget)
// between arrivals.  The decision (gap < threshold, sticky) is checked after
// every step.  Feed, step to Idle, next round = run_batch's pacing; feeding at
// arrival times = the schedule simulation (batch.hpp).
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "batch.hpp"
#include "engine.hpp"
#include "model.hpp"

namespace pge {

enum class StreamStatus : int {
    Decided = 0,     // gap < threshold after this step (no further work is needed)
    Idle = 1,        // nothing to grow until the next round arrives (or the shot is over)
    Stuck = 2,       // the syndrome is inconsistent with the model (a reject); no threshold given
    BudgetUsed = 3,  // budget spent, work remains
};

template <bool FIXED>
class Stream {
public:
    using Eng = Engine<FIXED>;

    // record_faults keeps each cluster's fault ids, record_null the
    // logical-flipping null vectors (inspection only).
    Stream(const Model& model, int over_grow_step, int bits_per_step, const GapRule& rule,
           double threshold = std::numeric_limits<double>::quiet_NaN(), bool record_faults = false,
           bool record_null = false)
        : m_(model), eng_(model, over_grow_step, bits_per_step, record_null, true, record_faults),
          rule_(rule), threshold_(threshold), have_threshold_(!std::isnan(threshold)) {
        begin();
    }

    // Start the next shot.
    void begin() {
        eng_.begin_shot();
        n_steps_ = 0;
        decided_ = false;
        decision_round_ = -1;
        decision_step_ = -1;
        gap_ = std::numeric_limits<double>::infinity();
    }

    // The next round's word arrived (round() + 1).  `n` must be its byte size.
    void feed_round(const uint8_t* word, size_t n) {
        const int k = eng_.current_round() + 1;
        if (k >= m_.total_rounds) throw std::invalid_argument("feed_round: every round of the shot has arrived");
        if (int32_t(n) != m_.round_word_bytes(k))
            throw std::invalid_argument("feed_round: round " + std::to_string(k) + " needs " +
                                        std::to_string(m_.round_word_bytes(k)) + " bytes, got " + std::to_string(n));
        eng_.feed_round(k, word);
    }

    // At most `budget` growth steps; returns early when decided or idle.
    StreamStatus step(int64_t budget) {
        if (decided_) return StreamStatus::Decided;
        for (int64_t i = 0; i < budget; ++i) {
            const StepStatus s = eng_.step();
            if (s == StepStatus::Stepped || s == StepStatus::Stuck) {
                ++n_steps_;
                gap_ = rule_.block(eng_);
                if (have_threshold_ && gap_ < threshold_) {
                    decided_ = true;
                    decision_round_ = eng_.current_round();
                    decision_step_ = n_steps_;
                    return StreamStatus::Decided;
                }
            }
            if (s == StepStatus::Stuck) return StreamStatus::Stuck;
            if (s == StepStatus::Idle) return StreamStatus::Idle;
        }
        return StreamStatus::BudgetUsed;
    }

    // ---------------------------------------------------------------- queries
    const Eng& engine() const { return eng_; }
    const GapRule& rule() const { return rule_; }
    int round() const { return eng_.current_round(); }
    int64_t n_steps() const { return n_steps_; }
    bool decided() const { return decided_; }
    int decision_round() const { return decision_round_; }
    int64_t decision_step() const { return decision_step_; }
    bool stuck() const { return eng_.stuck(); }
    bool rejected() const { return eng_.rejected(); }
    int first_round_le() const { return eng_.first_round_le(); }
    double threshold() const { return threshold_; }
    bool has_threshold() const { return have_threshold_; }
    // Current block gap (the rule's value after the last step).
    double gap() const { return rule_.block(eng_); }
    void gap_per_obs(double* out) const { rule_.per_obs(eng_, out); }

private:
    const Model& m_;
    Eng eng_;
    GapRule rule_;
    double threshold_;
    bool have_threshold_;
    int64_t n_steps_ = 0;
    bool decided_ = false;
    int decision_round_ = -1;
    int64_t decision_step_ = -1;
    double gap_ = std::numeric_limits<double>::infinity();
};

}  // namespace pge
