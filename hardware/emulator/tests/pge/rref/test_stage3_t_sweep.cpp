// test_stage3_t_sweep.cpp - unit test for Stage3TSweep.
//
// The harness muxes a real BankedRAM's ports: the test owns them while stage 3
// is idle (preload / read back), stage 3 during a sweep.  Reference: for each
// column in det_mask_final apply the m pivot / mask pairs in order; columns
// outside stay untouched.  Checks no pivots, one pivot, no match, pivots in
// order, columns outside the mask, the max-popcount-per-bank cycle count with
// a one-cycle update_finish, and 200 random transactions.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "lib/banked_ram.hpp"
#include "pge/rref/stage3_t_sweep.hpp"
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

Bits bits_at(int width, const std::vector<int>& positions) {
    Bits vector(width);
    for (int position : positions) vector[position] = 1;
    return vector;
}

Bits bit_xor(const Bits& a, const Bits& b) {
    Bits r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = a[i] ^ b[i];
    return r;
}

bool overlaps(const Bits& a, const Bits& b) {
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] && b[i]) return true;
    return false;
}

}  // namespace

// ------------------------------------------------------------------ harness --
SC_MODULE(Harness) {
    int banks, depth, width, m;

    sc_clock clock;
    sc_signal<bool> reset_signal, in_valid, update_finish, test_owns_memory;
    sc_signal<Bits> in_det_mask_final;
    sc_signal<bool> pre_valid, in_any_pivot;
    sc_signal<Bits> pre_det_mask;
    sc_vector<sc_signal<Bits>> in_pivot_bit, in_pivot_mask;

    // Stage 3's memory ports.
    sc_vector<sc_signal<bool>>     s3_rd_en, s3_wr_en;
    sc_vector<sc_signal<uint32_t>> s3_rd_addr, s3_wr_addr;
    sc_vector<sc_signal<Bits>>     s3_wr_data;

    // The test's memory ports, used while Stage 3 is idle.
    sc_vector<sc_signal<bool>>     tb_rd_en, tb_wr_en;
    sc_vector<sc_signal<uint32_t>> tb_rd_addr, tb_wr_addr;
    sc_vector<sc_signal<Bits>>     tb_wr_data;

    // What the RAM actually sees, plus the shared read data.
    sc_vector<sc_signal<bool>>     ram_rd_en, ram_wr_en;
    sc_vector<sc_signal<uint32_t>> ram_rd_addr, ram_wr_addr;
    sc_vector<sc_signal<Bits>>     ram_wr_data, ram_rd_data;

    emu::Stage3TSweep dut;
    emu::BankedRAM    ram;

    void mux() {
        const bool tb = test_owns_memory.read();
        for (int b = 0; b < banks; ++b) {
            ram_rd_en[b].write(tb ? tb_rd_en[b].read() : s3_rd_en[b].read());
            ram_rd_addr[b].write(tb ? tb_rd_addr[b].read() : s3_rd_addr[b].read());
            ram_wr_en[b].write(tb ? tb_wr_en[b].read() : s3_wr_en[b].read());
            ram_wr_addr[b].write(tb ? tb_wr_addr[b].read() : s3_wr_addr[b].read());
            ram_wr_data[b].write(tb ? tb_wr_data[b].read() : s3_wr_data[b].read());
        }
    }

    SC_CTOR(Harness) = delete;

    Harness(sc_module_name nm, int banks_in, int depth_in, int m_in)
        : sc_module(nm),
          banks(banks_in), depth(depth_in), width(banks_in * depth_in), m(m_in),
          clock("clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          in_pivot_bit("in_pb", m_in), in_pivot_mask("in_pm", m_in),
          s3_rd_en("s3_re", banks_in), s3_wr_en("s3_we", banks_in),
          s3_rd_addr("s3_ra", banks_in), s3_wr_addr("s3_wa", banks_in),
          s3_wr_data("s3_wd", banks_in),
          tb_rd_en("tb_re", banks_in), tb_wr_en("tb_we", banks_in),
          tb_rd_addr("tb_ra", banks_in), tb_wr_addr("tb_wa", banks_in),
          tb_wr_data("tb_wd", banks_in),
          ram_rd_en("m_re", banks_in), ram_wr_en("m_we", banks_in),
          ram_rd_addr("m_ra", banks_in), ram_wr_addr("m_wa", banks_in),
          ram_wr_data("m_wd", banks_in), ram_rd_data("m_rd", banks_in),
          dut("dut", banks_in, depth_in, m_in),
          ram("ram", banks_in, depth_in, banks_in * depth_in) {
        dut.clk(clock); dut.rst(reset_signal);
        dut.in_valid(in_valid);
        dut.in_det_mask_final(in_det_mask_final);
        dut.pre_valid(pre_valid);
        dut.in_any_pivot(in_any_pivot);
        dut.pre_det_mask(pre_det_mask);
        dut.update_finish(update_finish);
        for (int j = 0; j < m; ++j) {
            dut.in_pivot_bit[j](in_pivot_bit[j]);
            dut.in_pivot_mask[j](in_pivot_mask[j]);
        }
        ram.clk(clock);   // the store has no reset
        for (int b = 0; b < banks; ++b) {
            dut.rd_en[b](s3_rd_en[b]);   dut.rd_addr[b](s3_rd_addr[b]);
            dut.wr_en[b](s3_wr_en[b]);   dut.wr_addr[b](s3_wr_addr[b]);
            dut.wr_data[b](s3_wr_data[b]);
            dut.rd_data[b](ram_rd_data[b]);

            ram.rd_en[b](ram_rd_en[b]);  ram.rd_addr[b](ram_rd_addr[b]);
            ram.wr_en[b](ram_wr_en[b]);  ram.wr_addr[b](ram_wr_addr[b]);
            ram.wr_data[b](ram_wr_data[b]);
            ram.rd_data[b](ram_rd_data[b]);
        }

        SC_HAS_PROCESS(Harness);
        SC_METHOD(mux);
        sensitive << test_owns_memory;
        for (int b = 0; b < banks; ++b)
            sensitive << tb_rd_en[b] << tb_rd_addr[b] << tb_wr_en[b]
                      << tb_wr_addr[b] << tb_wr_data[b]
                      << s3_rd_en[b] << s3_rd_addr[b] << s3_wr_en[b]
                      << s3_wr_addr[b] << s3_wr_data[b];
    }

    // ---- test-side helpers -------------------------------------------
    int bank_of(int index)   const { return index % banks; }
    int offset_of(int index) const { return index / banks; }

    void drive_idle() {
        in_valid.write(false);
        in_det_mask_final.write(Bits(width));
        pre_valid.write(false);
        in_any_pivot.write(false);
        pre_det_mask.write(Bits(width));
        for (int j = 0; j < m; ++j) {
            in_pivot_bit[j].write(Bits(width));
            in_pivot_mask[j].write(Bits(width));
        }
        for (int b = 0; b < banks; ++b) {
            tb_rd_en[b].write(false); tb_rd_addr[b].write(0);
            tb_wr_en[b].write(false); tb_wr_addr[b].write(0);
            tb_wr_data[b].write(Bits(width));
        }
    }

    void advance_one_cycle() { sc_start(10, SC_NS); }
    void settle() {
        for (int i = 0; i < 16 && sc_pending_activity_at_current_time(); ++i)
            sc_start(SC_ZERO_TIME);
    }

    void apply_reset() {
        test_owns_memory.write(true);
        drive_idle();
        reset_signal.write(true);
        advance_one_cycle();
        reset_signal.write(false);
        drive_idle();
    }

    void poke_column(int index, const Bits& value) {
        const int b = bank_of(index);
        drive_idle();
        tb_wr_en[b].write(true);
        tb_wr_addr[b].write(static_cast<uint32_t>(offset_of(index)));
        tb_wr_data[b].write(value);
        advance_one_cycle();
        drive_idle();
    }

    Bits peek_column(int index) {
        const int b = bank_of(index);
        drive_idle();
        tb_rd_en[b].write(true);
        tb_rd_addr[b].write(static_cast<uint32_t>(offset_of(index)));
        advance_one_cycle();
        drive_idle();
        return ram_rd_data[b].read();
    }

    // One transaction; returns the cycles from in_valid to update_finish inclusive.
    int run(const Bits& det_mask, const std::vector<Bits>& pivot,
            const std::vector<Bits>& mask) {
        test_owns_memory.write(false);
        drive_idle();
        // the mask one cycle ahead, as stage 1 hands it to stage 2
        pre_valid.write(true);
        pre_det_mask.write(det_mask);
        settle();
        advance_one_cycle();
        drive_idle();
        in_valid.write(true);
        in_det_mask_final.write(det_mask);
        bool any_pivot = false;
        for (int j = 0; j < m; ++j) if (pivot[j].any()) any_pivot = true;
        in_any_pivot.write(any_pivot);
        for (int j = 0; j < m; ++j) {
            in_pivot_bit[j].write(pivot[j]);
            in_pivot_mask[j].write(mask[j]);
        }
        // update_finish may be high in the in_valid cycle itself: sample before every edge
        settle();
        int cycles = 1;
        while (!update_finish.read()) {
            advance_one_cycle();
            drive_idle();
            settle();
            ++cycles;
            if (cycles > 500) { check(false, "sweep never finished"); break; }
        }
        // this edge commits the last write; update_finish must be one cycle
        advance_one_cycle();
        drive_idle();
        settle();
        check(!update_finish.read(), "update_finish is a one-cycle pulse");

        test_owns_memory.write(true);
        drive_idle();
        advance_one_cycle();
        return cycles;
    }
};

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    const int BANKS = 4, DEPTH = 4, WIDTH = BANKS * DEPTH, M = 4;

    Harness harness("h", BANKS, DEPTH, M);
    std::vector<Bits> no_pivot(M, Bits(WIDTH));

    // Reference: apply the pivot chain to one column.
    auto swept = [&](const Bits& column, const std::vector<Bits>& pivot,
                     const std::vector<Bits>& mask) {
        Bits v = column;
        for (int j = 0; j < M; ++j)
            if (overlaps(v, pivot[j])) v = bit_xor(v, mask[j]);
        return v;
    };

    // --- 1. no pivots: memory untouched, finishes immediately ---
    harness.apply_reset();
    {
        harness.poke_column(5, bits_at(WIDTH, {5, 9}));
        const int cycles = harness.run(bits_at(WIDTH, {5, 9}), no_pivot, no_pivot);
        check(cycles == 1, "no pivots: update_finish in the in_valid cycle");
        check(harness.peek_column(5) == bits_at(WIDTH, {5, 9}),
              "no pivots: memory untouched");
    }

    // --- 2. one pivot, one matching column ---
    harness.apply_reset();
    {
        std::vector<Bits> pivot(M, Bits(WIDTH)), mask(M, Bits(WIDTH));
        pivot[0] = bits_at(WIDTH, {6});
        mask[0]  = bits_at(WIDTH, {7});

        harness.poke_column(2, bits_at(WIDTH, {6}));       // matches the pivot
        harness.run(bits_at(WIDTH, {2}), pivot, mask);
        check(harness.peek_column(2) == bits_at(WIDTH, {6, 7}),
              "one pivot: column XORed with the mask");
    }

    // --- 3. a column matching no pivot is left alone ---
    harness.apply_reset();
    {
        std::vector<Bits> pivot(M, Bits(WIDTH)), mask(M, Bits(WIDTH));
        pivot[0] = bits_at(WIDTH, {6});
        mask[0]  = bits_at(WIDTH, {7});

        harness.poke_column(3, bits_at(WIDTH, {1, 4}));    // no bit at 6
        harness.run(bits_at(WIDTH, {3}), pivot, mask);
        check(harness.peek_column(3) == bits_at(WIDTH, {1, 4}),
              "no match: column unchanged");
    }

    // --- 4. several pivots applied IN ORDER ---
    harness.apply_reset();
    {
        std::vector<Bits> pivot(M, Bits(WIDTH)), mask(M, Bits(WIDTH));
        pivot[0] = bits_at(WIDTH, {1});
        mask[0]  = bits_at(WIDTH, {8});    // sets bit 8 ...
        pivot[1] = bits_at(WIDTH, {8});    // ... which pivot 1 then matches
        mask[1]  = bits_at(WIDTH, {12});

        const Bits start = bits_at(WIDTH, {1});
        harness.poke_column(0, start);
        harness.run(bits_at(WIDTH, {0}), pivot, mask);

        // {1} -> ^{8} -> {1,8} -> matches pivot 1 -> ^{12} -> {1,8,12}
        check(harness.peek_column(0) == bits_at(WIDTH, {1, 8, 12}),
              "ordered chain: pivot 1 acts on pivot 0's result");
        check(harness.peek_column(0) == swept(start, pivot, mask),
              "ordered chain matches the reference");
    }

    // --- 5. columns outside det_mask_final are untouched ---
    harness.apply_reset();
    {
        std::vector<Bits> pivot(M, Bits(WIDTH)), mask(M, Bits(WIDTH));
        pivot[0] = bits_at(WIDTH, {6});
        mask[0]  = bits_at(WIDTH, {7});

        harness.poke_column(2,  bits_at(WIDTH, {6}));      // inside the mask
        harness.poke_column(11, bits_at(WIDTH, {6}));      // outside it
        harness.run(bits_at(WIDTH, {2}), pivot, mask);
        check(harness.peek_column(2) == bits_at(WIDTH, {6, 7}),
              "outside: the in-mask column was swept");
        check(harness.peek_column(11) == bits_at(WIDTH, {6}),
              "outside: the out-of-mask column was NOT swept");
    }

    // --- 6. cycle count is max-popcount-per-bank ---
    harness.apply_reset();
    {
        std::vector<Bits> pivot(M, Bits(WIDTH)), mask(M, Bits(WIDTH));
        pivot[0] = bits_at(WIDTH, {0});
        mask[0]  = bits_at(WIDTH, {15});

        // bank 1 holds three columns, the others at most one: three groups
        const Bits det = bits_at(WIDTH, {1, 5, 9, 2});
        for (int k : {1, 5, 9, 2}) harness.poke_column(k, bits_at(WIDTH, {0}));
        const int cycles = harness.run(det, pivot, mask);
        check(cycles == 3, "cycle count equals max-popcount-per-bank (got " +
                           std::to_string(cycles) + ", expected 3)");
        for (int k : {1, 5, 9, 2})
            check(harness.peek_column(k) == bits_at(WIDTH, {0, 15}),
                  "multi-group: column " + std::to_string(k) + " swept");
    }

    // --- 7. randomised against the reference ---
    {
        std::mt19937 rng(20260817);
        for (int trial = 0; trial < 200; ++trial) {
            harness.apply_reset();

            // Preload every column with a random value.
            std::vector<Bits> before(WIDTH, Bits(WIDTH));
            for (int k = 0; k < WIDTH; ++k) {
                for (int i = 0; i < WIDTH; ++i)
                    before[k][i] = (rng() % 100) < 30;
                harness.poke_column(k, before[k]);
            }

            Bits det(WIDTH);
            for (int k = 0; k < WIDTH; ++k) det[k] = (rng() % 2) != 0;

            std::vector<Bits> pivot(M, Bits(WIDTH)), mask(M, Bits(WIDTH));
            for (int j = 0; j < M; ++j) {
                if (rng() % 4 == 0) continue;          // some steps have no pivot
                pivot[j][rng() % WIDTH] = 1;
                for (int i = 0; i < WIDTH; ++i)
                    mask[j][i] = (rng() % 100) < 20;
            }

            harness.run(det, pivot, mask);

            for (int k = 0; k < WIDTH; ++k) {
                const Bits expected = det[k] ? swept(before[k], pivot, mask)
                                             : before[k];
                check(harness.peek_column(k) == expected,
                      "random trial " + std::to_string(trial) + ": column " +
                      std::to_string(k));
            }
        }
    }

    std::cout << (all_passed ? "test_stage3_t_sweep: PASS\n"
                             : "test_stage3_t_sweep: FAIL\n");
    return all_passed ? 0 : 1;
}
