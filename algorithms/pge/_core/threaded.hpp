// threaded.hpp - one Stream on its own thread behind two queues.
//
//   producer: begin() / feed_round() -> [input ring] -> engine thread -> [results] -> next_result()
//
// The producer blocks only when the ring is full.  The engine feeds every
// arrived round before each step, finishes a shot at its decision or when idle
// after its last round, drops later rounds of a finished shot (hardware abort)
// and calls the optional callback on its own thread.  Timestamps are seconds
// since construction.  One producer at a time; shots in order; results are
// timing dependent like the FPGA (schedule effect under a fast producer).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "batch.hpp"
#include "model.hpp"
#include "stream.hpp"

namespace pge {

struct StreamResult {
    int64_t shot = -1;
    double gap = 0.0;
    std::vector<double> gap_per_obs;   // empty unless the gap rule has a per-observable form
    bool rejected = false, stuck = false, decided = false;
    int decision_round = -1;           // rounds fed when decided (-1: not decided)
    int rounds_fed = 0;
    int64_t n_steps = 0;
    int first_round_le = -1;
    double t_begin = 0.0, t_last_round = -1.0, t_result = 0.0;   // t_last_round < 0: not all rounds pushed yet
};

template <bool FIXED>
class ThreadedStream {
public:
    using Callback = std::function<void(const StreamResult&)>;

    ThreadedStream(const Model& model, int over_grow_step, int bits_per_step, const GapRule& rule,
                   double threshold, size_t queue_rounds, Callback on_result = nullptr)
        : m_(model), R_(model.total_rounds), stream_(model, over_grow_step, bits_per_step, rule, threshold),
          callback_(std::move(on_result)), capacity_(queue_rounds < 2 ? 2 : queue_rounds) {
        if (R_ == 0) throw std::invalid_argument("model has no rounds");
        word_bytes_ = 1;
        for (int r = 0; r < R_; ++r) word_bytes_ = std::max<size_t>(word_bytes_, size_t(model.round_word_bytes(r)));
        kinds_.assign(capacity_, 0);
        shots_.assign(capacity_, 0);
        times_.assign(capacity_, 0.0);
        words_.assign(capacity_ * word_bytes_, 0);
        t0_ = std::chrono::steady_clock::now();
        thread_ = std::thread([this] { run(); });
    }

    ~ThreadedStream() { close(); }
    ThreadedStream(const ThreadedStream&) = delete;
    ThreadedStream& operator=(const ThreadedStream&) = delete;

    // ---------------------------------------------------------------- producer
    // Next shot; the previous one must be complete or already decided.
    int64_t begin() {
        rethrow();
        if (stopped_.load()) throw std::runtime_error("stream is closed");
        if (fed_ != 0 && fed_ != R_ && is_open(begun_ - 1))
            throw std::invalid_argument("begin: the previous shot has " + std::to_string(R_ - fed_) +
                                        " rounds still to feed and is not decided");
        const int64_t id = begun_;
        push(1, id, nullptr, 0);
        ++begun_;
        fed_ = 0;
        return id;
    }

    // Next round of the current shot; false when the engine has already
    // decided it (the round is consumed and dropped).
    bool feed_round(const uint8_t* word, size_t n) {
        rethrow();
        if (stopped_.load()) throw std::runtime_error("stream is closed");
        if (begun_ == 0) throw std::invalid_argument("feed_round before begin");
        if (fed_ >= R_) throw std::invalid_argument("feed_round: every round of the shot has been fed");
        if (int32_t(n) != m_.round_word_bytes(fed_))
            throw std::invalid_argument("feed_round: round " + std::to_string(fed_) + " needs " +
                                        std::to_string(m_.round_word_bytes(fed_)) + " bytes, got " + std::to_string(n));
        const double t = push(2, begun_ - 1, word, n);
        ++fed_;
        if (fed_ == R_) {                 // keep the time for a result the engine may already have produced
            std::lock_guard<std::mutex> lk(tl_mutex_);
            t_last_[begun_ - 1] = t;
        }
        return is_open(begun_ - 1);
    }

    int rounds_fed_of_current() const { return fed_; }
    bool is_open(int64_t shot) const { return shot >= begun_ ? false : shot > last_finished_.load(); }
    int64_t begun() const { return begun_; }
    int64_t pending() const { return begun_ - reported_.load(); }
    // Nothing queued and the engine asleep: every pushed round has been grown to quiescence.
    bool idle() const {
        return engine_sleeping_.load(std::memory_order_seq_cst) &&
               head_.load(std::memory_order_seq_cst) == tail_.load(std::memory_order_seq_cst);
    }

    // ---------------------------------------------------------------- consumer
    // Next finished shot; timeout_s < 0 waits, 0 polls.
    std::optional<StreamResult> next_result(double timeout_s) {
        rethrow();
        std::unique_lock<std::mutex> lk(res_mutex_);
        if (results_.empty()) {
            if (timeout_s < 0) {
                res_cv_.wait(lk, [&] { return !results_.empty() || stopped_.load() || has_error(); });
            } else if (timeout_s > 0) {
                res_cv_.wait_for(lk, std::chrono::duration<double>(timeout_s),
                                 [&] { return !results_.empty() || stopped_.load() || has_error(); });
            }
            if (results_.empty()) { lk.unlock(); rethrow(); return std::nullopt; }
        }
        StreamResult r = std::move(results_.front());
        results_.pop_front();
        lk.unlock();
        complete(r);
        return r;
    }

    std::vector<StreamResult> results() {
        rethrow();
        std::vector<StreamResult> out;
        {
            std::lock_guard<std::mutex> lk(res_mutex_);
            out.assign(results_.begin(), results_.end());
            results_.clear();
        }
        for (StreamResult& r : out) complete(r);
        return out;
    }

    // Stop the engine thread (unfinished shots are abandoned).  Idempotent.
    void close() {
        if (!stopped_.exchange(true)) {
            { std::lock_guard<std::mutex> lk(in_mutex_); }
            in_cv_.notify_all();
        }
        if (thread_.joinable()) thread_.join();
        res_cv_.notify_all();
    }

    bool closed() const { return stopped_.load(); }

    // Re-raise an error of the engine thread (once).
    void rethrow() {
        std::lock_guard<std::mutex> lk(err_mutex_);
        if (!error_.empty()) {
            std::string e;
            e.swap(error_);
            throw std::runtime_error("engine thread: " + e);
        }
    }

private:
    double now() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }
    bool has_error() {
        std::lock_guard<std::mutex> lk(err_mutex_);
        return !error_.empty();
    }

    // Fill in t_last_round of a shot decided before its last round was pushed.
    void complete(StreamResult& r) {
        std::lock_guard<std::mutex> lk(tl_mutex_);
        auto it = t_last_.find(r.shot);
        if (it != t_last_.end()) {
            if (r.t_last_round < 0) r.t_last_round = it->second;
            t_last_.erase(it);
        }
    }

    // Input ring push (kind 1 = begin, 2 = round); returns the message's timestamp.
    double push(int kind, int64_t shot, const uint8_t* word, size_t n) {
        size_t tail = tail_.load(std::memory_order_relaxed);
        size_t next = (tail + 1) % capacity_;
        if (next == head_.load(std::memory_order_acquire)) {       // full: wait for space
            std::unique_lock<std::mutex> lk(in_mutex_);
            in_cv_.wait(lk, [&] { return next != head_.load(std::memory_order_acquire) || stopped_.load() || has_error(); });
            if (stopped_.load()) throw std::runtime_error("stream is closed");
        }
        rethrow();
        const double t = now();
        kinds_[tail] = kind;
        shots_[tail] = shot;
        times_[tail] = t;
        if (n) std::memcpy(words_.data() + tail * word_bytes_, word, n);
        tail_.store(next, std::memory_order_seq_cst);
        if (engine_sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(in_mutex_);
            in_cv_.notify_all();
        }
        return t;
    }

    // Engine side: take every arrived message, stopping at the next shot's
    // begin while the current shot is still growing.
    void drain() {
        size_t head = head_.load(std::memory_order_relaxed);
        const size_t tail = tail_.load(std::memory_order_acquire);
        bool popped = false;
        while (head != tail) {
            const int kind = kinds_[head];
            if (kind == 1) {
                if (cur_shot_ >= 0 && !finished_) break;        // current shot still growing
                cur_shot_ = shots_[head];
                eng_fed_ = 0;
                finished_ = false;
                stream_.begin();
                cur_.t_begin = times_[head];
                cur_.t_last_round = -1.0;
            } else {
                if (cur_shot_ < 0) throw std::logic_error("round without begin");
                if (eng_fed_ >= R_) throw std::logic_error("more rounds than the shot has");
                const uint8_t* w = words_.data() + head * word_bytes_;
                if (!finished_) stream_.feed_round(w, size_t(m_.round_word_bytes(eng_fed_)));
                ++eng_fed_;
                if (eng_fed_ == R_) cur_.t_last_round = times_[head];
            }
            head = (head + 1) % capacity_;
            popped = true;
        }
        if (popped) {
            head_.store(head, std::memory_order_release);
            std::lock_guard<std::mutex> lk(in_mutex_);     // a blocked producer may be waiting for space
            in_cv_.notify_all();
        }
    }

    void finish_shot() {
        StreamResult r = cur_;
        r.shot = cur_shot_;
        r.gap = stream_.gap();
        if (stream_.rule().has_per_obs()) {
            r.gap_per_obs.assign(size_t(std::max(m_.n_obs, 1)), 0.0);
            stream_.gap_per_obs(r.gap_per_obs.data());
            r.gap_per_obs.resize(size_t(m_.n_obs));
        }
        r.rejected = stream_.rejected();
        r.stuck = stream_.stuck();
        r.decided = stream_.decided();
        r.decision_round = stream_.decided() ? stream_.decision_round() : -1;
        r.rounds_fed = stream_.round() + 1;
        r.n_steps = stream_.n_steps();
        r.first_round_le = stream_.first_round_le();
        r.t_result = now();
        finished_ = true;
        {
            std::lock_guard<std::mutex> lk(res_mutex_);
            results_.push_back(r);
        }
        last_finished_.store(cur_shot_, std::memory_order_seq_cst);
        reported_.fetch_add(1, std::memory_order_seq_cst);
        res_cv_.notify_all();
        if (callback_) callback_(r);
    }

    void run() {
        try {
            while (!stopped_.load(std::memory_order_relaxed)) {
                drain();
                bool worked = false;
                if (cur_shot_ >= 0 && !finished_) {
                    const StreamStatus st = stream_.step(1);
                    if (st == StreamStatus::Decided || st == StreamStatus::Stuck) {
                        finish_shot();
                        worked = true;
                    } else if (st == StreamStatus::BudgetUsed) {
                        worked = true;
                    } else if (eng_fed_ == R_) {            // Idle after the last round: accept
                        finish_shot();
                        worked = true;
                    }
                }
                if (cur_shot_ >= 0 && finished_ && eng_fed_ == R_) cur_shot_ = -1;   // tail consumed
                if (worked) continue;
                // Nothing to do until a message arrives.
                std::unique_lock<std::mutex> lk(in_mutex_);
                engine_sleeping_.store(true, std::memory_order_seq_cst);
                in_cv_.wait(lk, [&] {
                    return head_.load(std::memory_order_relaxed) != tail_.load(std::memory_order_seq_cst) ||
                           stopped_.load();
                });
                engine_sleeping_.store(false, std::memory_order_seq_cst);
            }
        } catch (const std::exception& e) {
            {
                std::lock_guard<std::mutex> lk(err_mutex_);
                error_ = e.what();
            }
            stopped_.store(true);
            { std::lock_guard<std::mutex> lk(in_mutex_); }
            in_cv_.notify_all();
            res_cv_.notify_all();
        }
    }

    const Model& m_;
    const int R_;
    Stream<FIXED> stream_;
    Callback callback_;

    // input ring
    const size_t capacity_;
    size_t word_bytes_ = 1;
    std::vector<int> kinds_;
    std::vector<int64_t> shots_;
    std::vector<double> times_;
    std::vector<uint8_t> words_;
    std::atomic<size_t> head_{0}, tail_{0};
    std::mutex in_mutex_;
    std::condition_variable in_cv_;
    std::atomic<bool> engine_sleeping_{false};

    // producer-side bookkeeping (producer thread only)
    int64_t begun_ = 0;
    int fed_ = 0;

    // engine-side state (engine thread only)
    int64_t cur_shot_ = -1;
    int eng_fed_ = 0;
    bool finished_ = false;
    StreamResult cur_;

    // results
    std::mutex res_mutex_;
    std::condition_variable res_cv_;
    std::deque<StreamResult> results_;
    std::atomic<int64_t> last_finished_{-1}, reported_{0};
    std::mutex tl_mutex_;
    std::unordered_map<int64_t, double> t_last_;   // producer's push time of each shot's last round

    std::atomic<bool> stopped_{false};
    std::mutex err_mutex_;
    std::string error_;
    std::thread thread_;
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace pge
