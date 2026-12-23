// test_stage2_classify.cpp - unit test for Stage2Classify.
//
// Reference: RefModel shadows s', b, b_L and N_L with the same formulas and
// replays the classification chain.  Directed cases (b all ones after reset,
// all independent / dependent, the row-op chain, N_L via the parity term, the
// L_new term and both cancelling, s' hit and miss, cluster validity three ways,
// short transaction) and 400 random transactions; everything runs at
// steps_per_cycle = m, 2 and 1 (only the latency may differ).
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/rref/stage2_classify.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;

void check(bool condition, const std::string& what) {
    if (!condition) {
        all_passed = false;
        std::cout << "  FAIL: " << what << "\n";
    }
}

// A width-bit vector with exactly the listed positions set.
Bits bits_at(int width, const std::vector<int>& positions) {
    Bits vector(width);
    for (int position : positions) vector[position] = 1;
    return vector;
}

Bits all_ones(int width) {
    Bits vector(width);
    for (int i = 0; i < width; ++i) vector[i] = 1;
    return vector;
}

// One transaction's stimulus.
struct Transaction {
    std::vector<Bits> M_prime;        // [m][width]
    std::vector<Bits> L_new;          // [m][n_obs]
    Bits det_mask;                    // [width]
    Bits s_new;                       // [width]
};

struct Expected {
    std::vector<Bits> pivot_bit;      // [m][width]
    std::vector<Bits> row_mask;       // [m][width]
    uint32_t          n_logical;
    bool              cluster_valid;
};

// --------------------------------------------------------------- reference --
struct RefModel {
    int width, m, n_obs;
    Bits s_prime, b;
    std::vector<Bits> b_L;
    uint32_t n_logical_errors;

    RefModel(int width_in, int m_in, int n_obs_in)
        : width(width_in), m(m_in), n_obs(n_obs_in),
          s_prime(width_in), b(width_in, 1), b_L(n_obs_in, Bits(width_in)),
          n_logical_errors(0) {}

    void reset() {
        s_prime = Bits(width);
        b       = Bits(width, 1);
        b_L.assign(n_obs, Bits(width));
        n_logical_errors = 0;
    }

    Expected run(const Transaction& txn) {
        Expected expected;
        expected.pivot_bit.assign(m, Bits(width));
        expected.row_mask.assign(m, Bits(width));

        std::vector<Bits> mprime = txn.M_prime;

        for (int i = 0; i < width; ++i)
            if (txn.s_new[i]) s_prime[i] = 1;

        for (int column = 0; column < m; ++column) {
            int pivot_row = -1;
            for (int i = 0; i < width; ++i)
                if (txn.det_mask[i] && b[i] && mprime[column][i]) {
                    pivot_row = i;
                    break;
                }

            if (pivot_row < 0) {
                bool flip = false;
                for (int obs = 0; obs < n_obs && !flip; ++obs) {
                    int parity = 0;
                    for (int i = 0; i < width; ++i)
                        if (b_L[obs][i] && mprime[column][i]) parity ^= 1;
                    if (parity ^ (txn.L_new[column][obs] ? 1 : 0)) flip = true;
                }
                if (flip) ++n_logical_errors;
                continue;
            }

            Bits pivot_bit(width);
            pivot_bit[pivot_row] = 1;
            Bits row_mask = mprime[column];
            row_mask[pivot_row] = 0;

            for (int later = column + 1; later < m; ++later)
                if (mprime[later][pivot_row])
                    for (int i = 0; i < width; ++i)
                        mprime[later][i] ^= row_mask[i];

            if (s_prime[pivot_row])
                for (int i = 0; i < width; ++i) s_prime[i] ^= row_mask[i];

            for (int obs = 0; obs < n_obs; ++obs)
                if (txn.L_new[column][obs]) b_L[obs][pivot_row] = 1;

            b[pivot_row] = 0;
            expected.pivot_bit[column] = pivot_bit;
            expected.row_mask[column]  = row_mask;
        }

        expected.n_logical = n_logical_errors;

        // post-transaction, as the model's is_valid() after add_columns()
        expected.cluster_valid = true;
        for (int i = 0; i < width; ++i)
            if (b[i] && s_prime[i] && txn.det_mask[i])
                expected.cluster_valid = false;

        return expected;
    }
};

// ----------------------------------------------------------------- harness --
struct Harness {
    int width, m, n_obs;

    sc_clock clock;
    sc_signal<bool> reset_signal, in_valid, out_valid, out_cluster_valid, out_verdict_valid, out_any_pivot;
    sc_signal<Bits> in_det_mask, in_s_new, out_det_mask;
    sc_signal<uint32_t> out_n_logical;
    sc_vector<sc_signal<Bits>> in_M_prime, in_L_new, out_pivot_bit, out_row_mask;

    emu::Stage2Classify dut;

    Harness(const std::string& prefix, int width_in, int m_in, int n_obs_in,
            int steps_per_cycle = 0)
        : width(width_in), m(m_in), n_obs(n_obs_in),
          clock((prefix + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
                sc_time(5, SC_NS), true),
          in_M_prime((prefix + "_in_mp").c_str(), m_in),
          in_L_new((prefix + "_in_ln").c_str(), m_in),
          out_pivot_bit((prefix + "_out_pb").c_str(), m_in),
          out_row_mask((prefix + "_out_rm").c_str(), m_in),
          dut((prefix + "_dut").c_str(), width_in, m_in, n_obs_in, steps_per_cycle) {
        dut.clk(clock);
        dut.rst(reset_signal);
        dut.in_valid(in_valid);
        dut.in_det_mask_final(in_det_mask);
        dut.in_s_new(in_s_new);
        dut.out_valid(out_valid);
        dut.out_det_mask_final(out_det_mask);
        dut.out_n_logical(out_n_logical);
        dut.out_cluster_valid(out_cluster_valid);
        dut.out_verdict_valid(out_verdict_valid);
        dut.out_any_pivot(out_any_pivot);
        for (int column = 0; column < m_in; ++column) {
            dut.in_M_prime[column](in_M_prime[column]);
            dut.in_L_new[column](in_L_new[column]);
            dut.out_pivot_bit[column](out_pivot_bit[column]);
            dut.out_pivot_mask[column](out_row_mask[column]);
        }
        drive_idle();
    }

    void drive_idle() {
        in_valid.write(false);
        in_det_mask.write(Bits(width));
        in_s_new.write(Bits(width));
        for (int column = 0; column < m; ++column) {
            in_M_prime[column].write(Bits(width));
            in_L_new[column].write(Bits(n_obs));
        }
    }

    void advance_one_cycle() { sc_start(10, SC_NS); }

    void apply_reset() {
        reset_signal.write(true);
        advance_one_cycle();
        reset_signal.write(false);
        drive_idle();
    }

    void run(const Transaction& txn) {
        in_valid.write(true);
        in_det_mask.write(txn.det_mask);
        in_s_new.write(txn.s_new);
        for (int column = 0; column < m; ++column) {
            in_M_prime[column].write(txn.M_prime[column]);
            in_L_new[column].write(txn.L_new[column]);
        }
        advance_one_cycle();
        drive_idle();                       // the inputs are gone after one cycle
        for (int cycle = 1; cycle < dut.cycles(); ++cycle) {
            check(!out_valid.read(), "out_valid low until the last group of steps");
            advance_one_cycle();
        }
        check(out_valid.read(),
              "out_valid asserted m / steps_per_cycle cycles after in_valid");
        check(out_det_mask.read() == txn.det_mask, "det_mask_final passed on");
    }

    void compare(const Expected& expected, const std::string& tag) {
        for (int column = 0; column < m; ++column) {
            check(out_pivot_bit[column].read() == expected.pivot_bit[column],
                  tag + ": pivot_bit[" + std::to_string(column) + "]");
            check(out_row_mask[column].read() == expected.row_mask[column],
                  tag + ": pivot_mask[" + std::to_string(column) + "]");
        }
        bool any = false;
        for (int column = 0; column < m; ++column) if (expected.pivot_bit[column].any()) any = true;
        check(out_any_pivot.read() == any, tag + ": any_pivot");
        check(out_n_logical.read() == expected.n_logical,
              tag + ": N_L got=" + std::to_string(out_n_logical.read()) +
              " exp=" + std::to_string(expected.n_logical));
        check(out_cluster_valid.read() == expected.cluster_valid,
              tag + ": cluster_valid got=" +
              std::to_string(out_cluster_valid.read()) + " exp=" +
              std::to_string(expected.cluster_valid));
    }
};

Transaction empty_transaction(int width, int m, int n_obs,
                              const Bits& det_mask) {
    Transaction txn;
    txn.M_prime.assign(m, Bits(width));
    txn.L_new.assign(m, Bits(n_obs));
    txn.det_mask = det_mask;
    txn.s_new    = Bits(width);
    return txn;
}


// Every case on one harness; run once per steps_per_cycle value.
void run_all(Harness& harness) {
    const int WIDTH = harness.width, M = harness.m, N_OBS = harness.n_obs;
    RefModel reference(WIDTH, M, N_OBS);
    const Bits whole_cluster = all_ones(WIDTH);

    // --- 1. after reset b is all ones, so the first column is independent ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction txn = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        txn.M_prime[0] = bits_at(WIDTH, {5});
        Expected expected = reference.run(txn);
        harness.run(txn);
        harness.compare(expected, "reset");
        check(harness.out_pivot_bit[0].read() == bits_at(WIDTH, {5}),
              "reset: first column pivots (b must reset to ALL ONES)");
        harness.advance_one_cycle();
    }

    // --- 2. all independent: distinct free rows ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction txn = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        for (int column = 0; column < M; ++column)
            txn.M_prime[column] = bits_at(WIDTH, {1 + column});
        Expected expected = reference.run(txn);
        harness.run(txn);
        harness.compare(expected, "all-independent");
        for (int column = 0; column < M; ++column)
            check(harness.out_pivot_bit[column].read().any(),
                  "all-independent: column " + std::to_string(column) +
                  " produced a pivot");
        harness.advance_one_cycle();
    }

    // --- 3. all dependent: those rows were pivoted by the transaction above ---
    {
        Transaction txn = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        for (int column = 0; column < M; ++column)
            txn.M_prime[column] = bits_at(WIDTH, {1 + column});
        Expected expected = reference.run(txn);
        harness.run(txn);
        harness.compare(expected, "all-dependent");
        for (int column = 0; column < M; ++column)
            check(!harness.out_pivot_bit[column].read().any(),
                  "all-dependent: column " + std::to_string(column) +
                  " produced no pivot");
        harness.advance_one_cycle();
    }

    // --- 4. the row-op chain: column 0's pivot XORs column 1 first ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction txn = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        txn.M_prime[0] = bits_at(WIDTH, {6, 7});
        txn.M_prime[1] = bits_at(WIDTH, {6, 7});
        Expected expected = reference.run(txn);
        harness.run(txn);
        harness.compare(expected, "row-op chain");
        check(harness.out_pivot_bit[0].read() == bits_at(WIDTH, {6}),
              "row-op chain: column 0 pivots at row 6");
        check(harness.out_row_mask[0].read() == bits_at(WIDTH, {7}),
              "row-op chain: its mask is row 7");
        harness.advance_one_cycle();
    }

    // --- 5. N_L via the parity term alone ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction setup = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        setup.M_prime[0] = bits_at(WIDTH, {9});
        setup.L_new[0]   = bits_at(N_OBS, {0});   // records b_L[0] at row 9
        Expected setup_expected = reference.run(setup);
        harness.run(setup);
        harness.compare(setup_expected, "N_L parity setup");
        harness.advance_one_cycle();

        const uint32_t before = harness.out_n_logical.read();
        Transaction dependent = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        dependent.M_prime[0] = bits_at(WIDTH, {9});   // parity 1, L_new 0
        Expected expected = reference.run(dependent);
        harness.run(dependent);
        harness.compare(expected, "N_L parity term");
        check(harness.out_n_logical.read() == before + 1,
              "N_L increments on the parity term alone");
        harness.advance_one_cycle();
    }

    // --- 6. N_L via the L_new term alone ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction setup = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        setup.M_prime[0] = bits_at(WIDTH, {11});      // no L_new, so b_L stays 0
        harness.run(setup);
        harness.compare(reference.run(setup), "N_L L_new setup");
        harness.advance_one_cycle();

        const uint32_t before = harness.out_n_logical.read();
        Transaction dependent = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        dependent.M_prime[0] = bits_at(WIDTH, {11});  // parity 0
        dependent.L_new[0]   = bits_at(N_OBS, {1});   // L_new 1
        Expected expected = reference.run(dependent);
        harness.run(dependent);
        harness.compare(expected, "N_L L_new term");
        check(harness.out_n_logical.read() == before + 1,
              "N_L increments on the L_new term alone");
        harness.advance_one_cycle();
    }

    // --- 7. both terms set, so they cancel: no logical error ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction setup = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        setup.M_prime[0] = bits_at(WIDTH, {13});
        setup.L_new[0]   = bits_at(N_OBS, {0});
        harness.run(setup);
        harness.compare(reference.run(setup), "N_L cancel setup");
        harness.advance_one_cycle();

        const uint32_t before = harness.out_n_logical.read();
        Transaction dependent = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        dependent.M_prime[0] = bits_at(WIDTH, {13});  // parity 1
        dependent.L_new[0]   = bits_at(N_OBS, {0});   // and L_new 1
        Expected expected = reference.run(dependent);
        harness.run(dependent);
        harness.compare(expected, "N_L cancel");
        check(harness.out_n_logical.read() == before,
              "N_L unchanged when the parity and L_new terms cancel");
        harness.advance_one_cycle();
    }

    // --- 8. s' transformation, hit and miss ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction hits_s_prime =
            empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        hits_s_prime.M_prime[0] = bits_at(WIDTH, {20, 21});
        hits_s_prime.s_new      = bits_at(WIDTH, {20});   // the pivot row itself
        Expected expected = reference.run(hits_s_prime);
        harness.run(hits_s_prime);
        harness.compare(expected, "s' hit");
        harness.advance_one_cycle();

        Transaction misses_s_prime =
            empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        misses_s_prime.M_prime[0] = bits_at(WIDTH, {24, 25});
        Expected expected_miss = reference.run(misses_s_prime);
        harness.run(misses_s_prime);
        harness.compare(expected_miss, "s' miss");
        harness.advance_one_cycle();
    }

    // --- 8b. cluster validity, the three ways the AND can be decided (explicit
    //         assertions beside the reference check) ---
    {
        // (i) a pivot-free row with a syndrome bit -> not valid
        harness.apply_reset();
        reference.reset();
        Transaction unexplained =
            empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        unexplained.s_new = bits_at(WIDTH, {30});
        Expected expected = reference.run(unexplained);
        harness.run(unexplained);
        harness.compare(expected, "validity: unexplained syndrome");
        check(!harness.out_cluster_valid.read(),
              "validity: a pivot-free row with s' set must read NOT valid");
        harness.advance_one_cycle();

        // (ii) the same syndrome bit on a row that gets a pivot -> valid
        harness.apply_reset();
        reference.reset();
        Transaction explained =
            empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        explained.M_prime[0] = bits_at(WIDTH, {30});
        explained.s_new      = bits_at(WIDTH, {30});
        Expected expected_explained = reference.run(explained);
        harness.run(explained);
        harness.compare(expected_explained, "validity: explained syndrome");
        check(harness.out_cluster_valid.read(),
              "validity: a pivoted row must not make the cluster invalid");
        harness.advance_one_cycle();

        // (iii) an unexplained syndrome bit outside det_mask -> still valid
        harness.apply_reset();
        reference.reset();
        Transaction foreign =
            empty_transaction(WIDTH, M, N_OBS, bits_at(WIDTH, {0, 1, 2, 3}));
        foreign.M_prime[0] = bits_at(WIDTH, {0});
        foreign.s_new      = bits_at(WIDTH, {30});   // outside det_mask
        Expected expected_foreign = reference.run(foreign);
        harness.run(foreign);
        harness.compare(expected_foreign, "validity: foreign syndrome");
        check(harness.out_cluster_valid.read(),
              "validity: a syndrome bit outside det_mask must not count");
        harness.advance_one_cycle();
    }

    // --- 9. short transaction: the unused slots are inert ---
    harness.apply_reset();
    reference.reset();
    {
        Transaction txn = empty_transaction(WIDTH, M, N_OBS, whole_cluster);
        txn.M_prime[0] = bits_at(WIDTH, {2});
        Expected expected = reference.run(txn);
        harness.run(txn);
        harness.compare(expected, "short transaction");
        for (int column = 1; column < M; ++column) {
            check(!harness.out_pivot_bit[column].read().any(),
                  "short: unused slot " + std::to_string(column) +
                  " produced no pivot");
            check(!harness.out_row_mask[column].read().any(),
                  "short: unused slot " + std::to_string(column) +
                  " produced no mask");
        }
        check(harness.out_n_logical.read() == 0,
              "short: unused slots do not move N_L");
        harness.advance_one_cycle();
    }

    // --- 10. randomised against the reference ---
    harness.apply_reset();
    reference.reset();
    {
        std::mt19937 rng(20260817);
        for (int trial = 0; trial < 400; ++trial) {
            // periodic reset, so free rows keep existing
            if (trial % 40 == 0) {
                harness.apply_reset();
                reference.reset();
            }

            // a partial det_mask: rows outside it must never become pivots
            Bits det_mask(WIDTH);
            for (int i = 0; i < WIDTH; ++i) det_mask[i] = (rng() % 4) != 0;

            Transaction txn = empty_transaction(WIDTH, M, N_OBS, det_mask);
            for (int column = 0; column < M; ++column) {
                if (rng() % 8 == 0) continue;          // leave the slot unused
                for (int i = 0; i < WIDTH; ++i)
                    if (det_mask[i] && (rng() % 100) < 25)
                        txn.M_prime[column][i] = 1;
                for (int obs = 0; obs < N_OBS; ++obs)
                    txn.L_new[column][obs] = (rng() % 2) ? 1 : 0;
            }
            for (int i = 0; i < WIDTH; ++i)
                if (det_mask[i] && (rng() % 100) < 10) txn.s_new[i] = 1;

            Expected expected = reference.run(txn);
            harness.run(txn);
            harness.compare(expected, "random trial " + std::to_string(trial));
            harness.advance_one_cycle();
        }
    }

}

}  // namespace

int sc_main(int, char*[]) {
    const int WIDTH = 32, M = 4, N_OBS = 2;

    // every module exists before the first sc_start
    Harness one_cycle("h4", WIDTH, M, N_OBS);          // default: all M steps in one cycle
    Harness two_cycles("h2", WIDTH, M, N_OBS, 2);
    Harness four_cycles("h1", WIDTH, M, N_OBS, 1);
    check(one_cycle.dut.cycles() == 1 && two_cycles.dut.cycles() == 2 &&
          four_cycles.dut.cycles() == 4, "cycles = m / steps_per_cycle");

    for (Harness* harness : {&one_cycle, &two_cycles, &four_cycles}) {
        std::cout << "steps_per_cycle " << harness->dut.steps_per_cycle() << "\n";
        run_all(*harness);
    }

    std::cout << (all_passed ? "test_stage2_classify: PASS\n"
                             : "test_stage2_classify: FAIL\n");
    return all_passed ? 0 : 1;
}
