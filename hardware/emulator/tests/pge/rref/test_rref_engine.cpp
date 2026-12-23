// test_rref_engine.cpp - replay an RREF vector set through RREFEngine against
// the Python golden model.
//
// Usage: test_rref_engine <vectors_dir>  (rref_*.mem + manifest.json from
// hardware/verification/pge/rref/gen_rref_vectors.py, which records
// IncrementalRREFGlobal's complete state after every transaction).  After each
// transaction M_T inside some det_mask, b, b_L, s', N_L and det_mask are
// compared; the store is filled with junk before every shot (no reset).  The
// cycle protocol is checked here: out_valid a one-cycle pulse with a constant
// latency, verdict buses zero outside it, update_finish at or after out_valid.
#include <systemc>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "pge/rref/rref_engine.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;
using nlohmann::json;

namespace {

// ------------------------------------------------------------------ reading --
// a .mem line is binary, MSB first (the order emu::Bits streams in)
Bits bits_from_mem_line(const std::string& line) {
    Bits value(line.size());
    for (std::size_t i = 0; i < line.size(); ++i)
        value[line.size() - 1 - i] = (line[i] == '1') ? 1 : 0;
    return value;
}

uint32_t uint_from_mem_line(const std::string& line) {
    uint32_t value = 0;
    for (char c : line) value = (value << 1) | (c == '1' ? 1u : 0u);
    return value;
}

std::vector<std::string> read_mem_lines(const std::string& dir,
                                        const std::string& name) {
    std::ifstream file(dir + "/rref_" + name + ".mem");   // the set's files carry an rref_ prefix
    if (!file) throw std::runtime_error("cannot open rref_" + name + ".mem");

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

// Flat files, one value per line; strides (see gen_rref_vectors.py):
//   fault f of transaction t   ->  first_fault_of[t] + f
//   b_L[l]       after t       ->  t*n_observables + l
//   det_mask[c]  after t       ->  t*n_cluster_slots + c
//   M_T[k]       after t       ->  t*detector_index_space + k
struct VectorSet {
    int banks = 0, depth = 0, detector_index_space = 0;
    int faults_per_transaction = 0, n_cluster_slots = 0, n_observables = 0;
    int n_transactions = 0, n_faults_total = 0;
    std::vector<std::string> transaction_labels;

    std::vector<int>  faults_in_transaction, first_fault_of, is_shot_start;

    std::vector<Bits> in_M, in_c_idx, in_s_new, in_L_new;
    std::vector<int>  in_last, in_slot;   // in_slot: the surviving slot, per fault

    std::vector<uint32_t> expected_n_logical;
    std::vector<int>      expected_cluster_valid;
    std::vector<Bits>     expected_c_idx, expected_b, expected_s_prime;
    std::vector<Bits>     expected_b_L, expected_det_mask, expected_M_T;
};

std::vector<Bits> read_bit_vectors(const std::string& dir,
                                   const std::string& name) {
    std::vector<Bits> values;
    for (const std::string& line : read_mem_lines(dir, name))
        values.push_back(bits_from_mem_line(line));
    return values;
}

std::vector<int> read_small_ints(const std::string& dir,
                                 const std::string& name) {
    std::vector<int> values;
    for (const std::string& line : read_mem_lines(dir, name))
        values.push_back(static_cast<int>(uint_from_mem_line(line)));
    return values;
}

VectorSet load_vector_set(const std::string& dir) {
    std::ifstream manifest_file(dir + "/manifest.json");
    if (!manifest_file)
        throw std::runtime_error("cannot open " + dir + "/manifest.json");
    json manifest;
    manifest_file >> manifest;

    VectorSet set;
    set.banks                  = manifest.at("banks");
    set.depth                  = manifest.at("depth");
    set.detector_index_space   = manifest.at("detector_index_space");
    set.faults_per_transaction = manifest.at("faults_per_transaction");
    set.n_cluster_slots        = manifest.at("n_cluster_slots");
    set.n_observables          = manifest.at("n_observables");
    set.n_transactions         = manifest.at("n_transactions");
    set.n_faults_total         = manifest.at("n_faults_total");
    set.transaction_labels =
        manifest.at("transaction_labels").get<std::vector<std::string>>();

    set.faults_in_transaction = read_small_ints(dir, "txn_n_faults");
    set.is_shot_start         = read_small_ints(dir, "txn_shot_start");
    set.in_last               = read_small_ints(dir, "in_last");
    set.in_slot               = read_small_ints(dir, "in_slot");

    set.in_M     = read_bit_vectors(dir, "in_M");
    set.in_c_idx = read_bit_vectors(dir, "in_c_idx");
    set.in_s_new = read_bit_vectors(dir, "in_s_new");
    set.in_L_new = read_bit_vectors(dir, "in_L_new");

    set.expected_cluster_valid = read_small_ints(dir, "exp_cluster_valid");
    set.expected_c_idx    = read_bit_vectors(dir, "exp_c_idx");
    set.expected_b        = read_bit_vectors(dir, "exp_b");
    set.expected_s_prime  = read_bit_vectors(dir, "exp_s_prime");
    set.expected_b_L      = read_bit_vectors(dir, "exp_b_L");
    set.expected_det_mask = read_bit_vectors(dir, "exp_det_mask");
    set.expected_M_T      = read_bit_vectors(dir, "exp_M_T");

    for (const std::string& line : read_mem_lines(dir, "exp_n_logical"))
        set.expected_n_logical.push_back(uint_from_mem_line(line));

    set.first_fault_of.resize(set.n_transactions);
    int running = 0;
    for (int t = 0; t < set.n_transactions; ++t) {
        set.first_fault_of[t] = running;
        running += set.faults_in_transaction[t];
    }

    // fail on a truncated or mismatched set
    const int W = set.detector_index_space;
    auto require = [&](bool condition, const std::string& what) {
        if (!condition) throw std::runtime_error("vector set malformed: " + what);
    };
    require(running == set.n_faults_total, "fault counts do not sum");
    require(int(set.faults_in_transaction.size()) == set.n_transactions,
            "txn_n_faults length");
    require(int(set.in_M.size()) == set.n_faults_total, "in_M length");
    require(int(set.in_last.size()) == set.n_faults_total, "in_last length");
    require(int(set.in_slot.size()) == set.n_faults_total, "in_slot length");
    require(int(set.expected_M_T.size()) == set.n_transactions * W,
            "exp_M_T length");
    require(int(set.expected_det_mask.size())
            == set.n_transactions * set.n_cluster_slots, "exp_det_mask length");
    require(int(set.expected_b_L.size())
            == set.n_transactions * set.n_observables, "exp_b_L length");
    require(int(set.expected_b.size()) == set.n_transactions, "exp_b length");
    require(!set.in_M.empty() && int(set.in_M[0].size()) == W,
            "in_M width disagrees with the manifest");
    return set;
}

// ------------------------------------------------------------------ harness --
int failure_count = 0;
const int MAX_REPORTED_FAILURES = 20;

void report(const std::string& what) {
    if (++failure_count <= MAX_REPORTED_FAILURES)
        std::cout << "  FAIL: " << what << "\n";
    else if (failure_count == MAX_REPORTED_FAILURES + 1)
        std::cout << "  ... further failures suppressed\n";
}

struct Harness {
    const VectorSet& set;

    sc_clock        clock;
    sc_signal<bool> reset_signal, in_valid, in_last;
    // slot list for a c_idx vector (engine defaults: one entry per slot)
    static Bits named_of(const Bits& c_idx) {
        int bits = 1; while ((1 << bits) < int(c_idx.size())) ++bits;
        return emu::named_from_onehot(c_idx, int(c_idx.size()), bits);
    }
    sc_signal<Bits> in_M, in_c_idx, in_s_new, in_L_new, in_named;
    sc_signal<uint32_t> in_slot;

    sc_signal<bool>     out_valid, out_cluster_valid, out_update_finish;
    sc_signal<uint32_t> out_n_logical;
    sc_signal<Bits>     out_c_idx;

    emu::RREFEngine engine;

    explicit Harness(const VectorSet& vector_set)
        : set(vector_set),
          clock("clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          engine("engine", vector_set.banks, vector_set.depth,
                 vector_set.faults_per_transaction,
                 vector_set.n_cluster_slots, vector_set.n_observables) {
        engine.clk(clock);           engine.rst(reset_signal);
        engine.in_valid(in_valid);   engine.in_last(in_last);
        engine.in_M(in_M);           engine.in_c_idx(in_c_idx); engine.in_named(in_named);
        engine.in_slot(in_slot);
        engine.in_s_new(in_s_new);   engine.in_L_new(in_L_new);
        engine.out_valid(out_valid);
        engine.out_n_logical(out_n_logical);
        engine.out_cluster_valid(out_cluster_valid);
        engine.out_c_idx(out_c_idx);
        engine.out_update_finish(out_update_finish);
        drive_idle();
    }

    void drive_idle() {
        in_valid.write(false);
        in_last.write(false);
        in_M.write(Bits(set.detector_index_space));
        in_c_idx.write(Bits(set.n_cluster_slots));
        in_named.write(named_of(Bits(set.n_cluster_slots)));
        in_s_new.write(Bits(set.detector_index_space));
        in_L_new.write(Bits(set.n_observables));
    }

    void advance_one_cycle() { sc_start(10, SC_NS); }

    void apply_reset() {
        drive_idle();
        reset_signal.write(true);
        advance_one_cycle();
        reset_signal.write(false);
        drive_idle();
    }

    // junk in M_T, as an uninitialised LUTRAM: no column may be read before it is extended
    std::mt19937 junk_rng{0x5EED0001u};
    void fill_junk() {
        for (int k = 0; k < set.detector_index_space; ++k) {
            Bits word(set.detector_index_space);
            for (int i = 0; i < set.detector_index_space; ++i) word[i] = junk_rng() & 1u;
            engine.debug_poke_column(k, word);
        }
    }

    // the verdict buses must read zero whenever out_valid is low
    void check_verdict_gated(const std::string& where) {
        if (out_valid.read()) return;
        if (out_n_logical.read() != 0)
            report(where + ": n_logical not zero while out_valid is low");
        if (out_cluster_valid.read())
            report(where + ": cluster_valid not zero while out_valid is low");
        if (out_c_idx.read().any())
            report(where + ": c_idx not zero while out_valid is low");
    }
};

// ------------------------------------------------------------------- replay --
// The engine's state against the model's (names = IncrementalRREFGlobal's attributes).
void compare_state(const emu::RREFState& state, const VectorSet& set,
                   int transaction, const std::string& label) {
    const int W = set.detector_index_space;
    const std::string where =
        "txn " + std::to_string(transaction) + " (" + label + ")";

    if (state.n_logical != set.expected_n_logical[transaction]) {
        std::ostringstream message;
        message << where << ": N_L got=" << state.n_logical
                << " exp=" << set.expected_n_logical[transaction];
        report(message.str());
    }
    if (state.b != set.expected_b[transaction]) {
        std::ostringstream message;
        message << where << ": b\n      got=" << state.b
                << "\n      exp=" << set.expected_b[transaction];
        report(message.str());
    }
    if (state.s_prime != set.expected_s_prime[transaction]) {
        std::ostringstream message;
        message << where << ": s_prime\n      got=" << state.s_prime
                << "\n      exp=" << set.expected_s_prime[transaction];
        report(message.str());
    }
    for (int observable = 0; observable < set.n_observables; ++observable) {
        const Bits& expected =
            set.expected_b_L[transaction * set.n_observables + observable];
        if (state.b_L[observable] != expected) {
            std::ostringstream message;
            message << where << ": b_L[" << observable << "]";
            report(message.str());
        }
    }
    // the model keeps a merged mask in every participating slot, the engine in
    // the survivor only: a slot is empty or equal, and the unions are equal
    Bits got_union(W), expected_union(W);
    for (int cluster = 0; cluster < set.n_cluster_slots; ++cluster) {
        const Bits& expected =
            set.expected_det_mask[transaction * set.n_cluster_slots + cluster];
        const Bits& got = state.det_mask[cluster];
        for (int k = 0; k < W; ++k) {
            if (got[k]) got_union[k] = 1;
            if (expected[k]) expected_union[k] = 1;
        }
        if (got.any() && got != expected) {
            std::ostringstream message;
            message << where << ": det_mask[" << cluster << "]"
                    << "\n      got=" << got
                    << "\n      exp=" << expected;
            report(message.str());
        }
    }
    if (got_union != expected_union) {
        std::ostringstream message;
        message << where << ": union of det_mask"
                << "\n      got=" << got_union
                << "\n      exp=" << expected_union;
        report(message.str());
    }
    // only columns inside some det_mask are defined; the rest hold junk
    Bits inside(W);
    for (int cluster = 0; cluster < set.n_cluster_slots; ++cluster) {
        const Bits& dm = set.expected_det_mask[transaction * set.n_cluster_slots + cluster];
        for (int k = 0; k < W; ++k) if (dm[k]) inside[k] = 1;
    }
    for (int detector = 0; detector < W; ++detector) {
        if (!inside[detector]) continue;
        const Bits& expected = set.expected_M_T[transaction * W + detector];
        if (state.M_T[detector] != expected) {
            std::ostringstream message;
            message << where << ": M_T[" << detector << "]"
                    << "\n      got=" << state.M_T[detector]
                    << "\n      exp=" << expected;
            report(message.str());
        }
    }
}

// One transaction: stream the faults, wait for the verdict and the sweep, then
// compare.  Returns the out_valid latency after the final beat (-1 if none).
int replay_transaction(Harness& harness, const VectorSet& set,
                       int transaction) {
    const std::string& label = set.transaction_labels[transaction];
    const std::string  where =
        "txn " + std::to_string(transaction) + " (" + label + ")";

    if (set.is_shot_start[transaction]) {
        harness.fill_junk();
        harness.apply_reset();
    }

    const int n_faults    = set.faults_in_transaction[transaction];
    const int first_fault = set.first_fault_of[transaction];

    for (int fault = 0; fault < n_faults; ++fault) {
        const int line = first_fault + fault;
        harness.in_valid.write(true);
        harness.in_last.write(set.in_last[line] != 0);
        harness.in_M.write(set.in_M[line]);
        harness.in_c_idx.write(set.in_c_idx[line]);
        harness.in_named.write(harness.named_of(set.in_c_idx[line]));
        harness.in_slot.write(uint32_t(set.in_slot[line]));
        harness.in_s_new.write(set.in_s_new[line]);
        harness.in_L_new.write(set.in_L_new[line]);
        harness.advance_one_cycle();
        harness.drive_idle();
        harness.check_verdict_gated(where + " during streaming");
    }

    // wait for the verdict (bounded so a hang fails)
    int latency = 0;
    while (!harness.out_valid.read()) {
        if (harness.out_update_finish.read())
            report(where + ": update_finish arrived BEFORE out_valid");
        harness.check_verdict_gated(where + " before out_valid");
        harness.advance_one_cycle();
        if (++latency > 8) {
            report(where + ": out_valid never arrived");
            return -1;
        }
    }

    // the verdict on its one valid cycle
    if (harness.out_n_logical.read() != set.expected_n_logical[transaction]) {
        std::ostringstream message;
        message << where << ": out_n_logical got="
                << harness.out_n_logical.read()
                << " exp=" << set.expected_n_logical[transaction];
        report(message.str());
    }
    if (harness.out_cluster_valid.read()
        != (set.expected_cluster_valid[transaction] != 0))
        report(where + ": out_cluster_valid mismatch");
    if (harness.out_c_idx.read() != set.expected_c_idx[transaction]) {
        std::ostringstream message;
        message << where << ": out_c_idx\n      got=" << harness.out_c_idx.read()
                << "\n      exp=" << set.expected_c_idx[transaction];
        report(message.str());
    }

    // update_finish is high while the last write data is presented (it may
    // coincide with out_valid); the write commits on that edge
    bool committed = harness.out_update_finish.read();
    harness.advance_one_cycle();
    if (harness.out_valid.read())
        report(where + ": out_valid is not a one-cycle pulse");

    int sweep_cycles = 0;
    while (!committed) {
        harness.check_verdict_gated(where + " during the sweep");
        committed = harness.out_update_finish.read();
        harness.advance_one_cycle();
        if (!committed && ++sweep_cycles > 4 * set.depth + 16) {
            report(where + ": update_finish never arrived");
            return latency;
        }
    }
    if (harness.out_update_finish.read())
        report(where + ": update_finish is not a one-cycle pulse");

    compare_state(harness.engine.debug_state(), set, transaction, label);
    return latency;
}

}  // namespace

int sc_main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "usage: test_rref_engine <vectors_dir>\n";
        return 2;
    }
    const std::string vectors_dir = argv[1];

    VectorSet set;
    try {
        set = load_vector_set(vectors_dir);
    } catch (const std::exception& error) {
        std::cerr << "test_rref_engine: " << error.what() << "\n";
        return 2;
    }

    std::cout << "test_rref_engine: " << vectors_dir << "\n"
              << "  width " << set.detector_index_space
              << "  banks " << set.banks << "  depth " << set.depth
              << "  m " << set.faults_per_transaction
              << "  C " << set.n_cluster_slots
              << "  L " << set.n_observables << "\n"
              << "  " << set.n_transactions << " transactions, "
              << set.n_faults_total << " faults\n";

    Harness harness(set);
    harness.apply_reset();

    // the verdict latency must be the same on every transaction
    int first_latency = -1;
    for (int transaction = 0; transaction < set.n_transactions; ++transaction) {
        const int latency = replay_transaction(harness, set, transaction);
        if (latency < 0) break;
        if (first_latency < 0) {
            first_latency = latency;
        } else if (latency != first_latency) {
            std::cout << "  FAIL: txn " << transaction
                      << ": out_valid latency " << latency
                      << " differs from " << first_latency << "\n";
            ++failure_count;
        }
    }

    std::cout << "  out_valid arrives " << first_latency
              << " cycles after the final fault beat\n";
    std::cout << (failure_count == 0
                  ? "test_rref_engine: PASS\n"
                  : "test_rref_engine: FAIL (" + std::to_string(failure_count)
                    + " mismatches)\n");
    return failure_count == 0 ? 0 : 1;
}
