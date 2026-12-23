// test_check_tables.cpp - unit test for CheckTables (one bank).
//
// Reference: available / dp / owner arrays updated by the module's rules; after
// every operation the stored words (peek) and the read ports must match.
// DEPTH=6, DMAX=5, VW_BITS=8, SLOT_BITS=3; the available image is the same
// formula tb_CheckTables uses (gen_check_tables_mems.py).  Checks walk, update
// (upd_still_available, dp min, owner), seed, read-during-write, a random mix
// of 400 operations and the image restored by a final walk.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/check_tables.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

constexpr int DEPTH = 6, DMAX = 5, VW_BITS = 8, SLOT_BITS = 3;
constexpr uint32_t INF = (1u << VW_BITS) - 1u;

uint32_t image_row(int o) {
    if (o == 4) return 1u << 2;        // single bit
    if (o == 5) return 0;              // empty row
    uint32_t w = 0;
    for (int p = 0; p < DMAX; ++p)
        if ((o * 7 + p * 3) % 5 < 3) w |= 1u << p;
    return w;
}

Bits word(uint32_t v, int width) {
    Bits b(width);
    for (int i = 0; i < width; ++i) b[i] = (v >> i) & 1u;
    return b;
}
uint32_t to_u32(const Bits& b) {
    uint32_t v = 0;
    for (std::size_t i = 0; i < b.size(); ++i) if (b[i]) v |= 1u << i;
    return v;
}

struct Ref {
    uint32_t avail[DEPTH], dp[DEPTH], owner[DEPTH];
    void walk() {
        for (int o = 0; o < DEPTH; ++o) { avail[o] = image_row(o); dp[o] = INF; owner[o] = 0; }
    }
    bool update(int o, int p, uint32_t vw, uint32_t slot) {
        avail[o] &= ~(1u << p);
        if (vw < dp[o]) dp[o] = vw;
        owner[o] = slot;
        return avail[o] != 0;
    }
    void seed(int o, uint32_t slot) { dp[o] = 0; owner[o] = slot; }
};

struct Harness {
    sc_clock clk;
    sc_signal<uint32_t> rd_offset, dp_word, owner_offset, owner_slot;
    sc_signal<Bits>     available_word;
    sc_signal<bool>     upd_valid, upd_still_available, seed_valid, walk_valid;
    sc_signal<uint32_t> upd_offset, upd_position, upd_vw, upd_slot;
    sc_signal<uint32_t> seed_offset, seed_slot, walk_offset;
    emu::CheckTables dut;
    Ref ref{};

    Harness(const char* nm)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          dut(nm, DEPTH, DMAX, VW_BITS, SLOT_BITS) {
        dut.clk(clk);
        dut.rd_offset(rd_offset); dut.available_word(available_word); dut.dp_word(dp_word);
        dut.owner_offset(owner_offset); dut.owner_slot(owner_slot);
        dut.upd_valid(upd_valid); dut.upd_offset(upd_offset); dut.upd_position(upd_position);
        dut.upd_vw(upd_vw); dut.upd_slot(upd_slot); dut.upd_still_available(upd_still_available);
        dut.seed_valid(seed_valid); dut.seed_offset(seed_offset); dut.seed_slot(seed_slot);
        dut.walk_valid(walk_valid); dut.walk_offset(walk_offset);
        std::vector<Bits> img;
        for (int o = 0; o < DEPTH; ++o) img.push_back(word(image_row(o), DMAX));
        dut.load_image(img);
        idle();
    }
    // the combinational chain is up to four deltas deep
    void settle() {
        for (int i = 0; i < 8 && sc_pending_activity_at_current_time(); ++i)
            sc_start(SC_ZERO_TIME);
    }
    void edge()   { sc_start(10, SC_NS); }
    void idle() {
        upd_valid.write(false); seed_valid.write(false); walk_valid.write(false);
        upd_offset.write(0); upd_position.write(0); upd_vw.write(0); upd_slot.write(0);
        seed_offset.write(0); seed_slot.write(0); walk_offset.write(0);
    }

    // stored words vs reference
    void check_tables(const std::string& tag) {
        for (int o = 0; o < DEPTH; ++o) {
            const std::string t = tag + " o=" + std::to_string(o);
            chk(to_u32(dut.peek_available(o)) == ref.avail[o], t + ": available");
            chk(dut.peek_dp(o) == ref.dp[o], t + ": dp");
            chk(dut.peek_owner(o) == ref.owner[o], t + ": owner");
        }
    }
    // read ports vs reference, every offset
    void check_reads(const std::string& tag) {
        for (int o = 0; o < DEPTH; ++o) {
            rd_offset.write(o); owner_offset.write(o);
            settle();
            const std::string t = tag + " o=" + std::to_string(o);
            chk(to_u32(available_word.read()) == ref.avail[o], t + ": available_word");
            chk(dp_word.read() == ref.dp[o], t + ": dp_word");
            chk(owner_slot.read() == ref.owner[o], t + ": owner_slot");
        }
    }

    void walk(const std::string& tag) {
        // junk on the inactive inputs: the walk must not pick any of it up
        upd_offset.write(1); upd_position.write(1); upd_vw.write(3); upd_slot.write(5);
        seed_offset.write(2); seed_slot.write(6);
        for (int o = 0; o < DEPTH; ++o) {
            walk_valid.write(true); walk_offset.write(o);
            edge();
        }
        idle();
        ref.walk();
        check_tables(tag);
    }
    void update(int o, int p, uint32_t vw, uint32_t slot, const std::string& tag) {
        upd_valid.write(true); upd_offset.write(o); upd_position.write(p);
        upd_vw.write(vw); upd_slot.write(slot);
        settle();
        const bool exp_still = (ref.avail[o] & ~(1u << p)) != 0;
        chk(upd_still_available.read() == exp_still, tag + ": upd_still_available");
        edge();
        idle();
        ref.update(o, p, vw, slot);
        check_tables(tag);
    }
    void seed(int o, uint32_t slot, const std::string& tag) {
        seed_valid.write(true); seed_offset.write(o); seed_slot.write(slot);
        edge();
        idle();
        ref.seed(o, slot);
        check_tables(tag);
    }
};

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("ct");

    // --- 1. walk ---
    h.settle();
    chk(!h.upd_still_available.read(), "upd_still_available low when idle");
    h.walk("first walk");
    h.check_reads("after first walk");
    chk(h.ref.avail[0] != 0 && __builtin_popcount(h.ref.avail[0]) >= 3, "row 0 has >= 3 bits");

    // --- 2. clear bits one at a time on row 0, then the empty row ---
    {
        uint32_t w = h.ref.avail[0];
        int n = 0;
        while (w) {
            const int p = __builtin_ctz(w);
            h.update(0, p, 50, 1, "clear row 0 bit " + std::to_string(p));
            w &= ~(1u << p);
            ++n;
        }
        chk(h.ref.avail[0] == 0, "row 0 emptied");
        h.update(5, 1, 50, 1, "update on the empty row");
    }

    // --- 3. dp min and owner ---
    h.update(1, 0, 20, 2, "dp 20");
    chk(h.dut.peek_dp(1) == 20, "dp takes 20");
    h.update(1, 1, 10, 3, "dp 10");
    chk(h.dut.peek_dp(1) == 10, "dp takes 10");
    h.update(1, 2, 15, 4, "dp 15");
    chk(h.dut.peek_dp(1) == 10 && h.dut.peek_owner(1) == 4, "dp keeps 10, owner follows");

    // --- 4. seed ---
    {
        const uint32_t before = h.ref.avail[2];
        h.seed(2, 5, "seed row 2");
        chk(h.dut.peek_dp(2) == 0 && h.dut.peek_owner(2) == 5, "seed writes dp 0 and owner");
        chk(to_u32(h.dut.peek_available(2)) == before, "seed leaves available alone");
    }

    // --- 5. reads during a write return the old word ---
    {
        const int o = 3;
        const uint32_t old_avail = h.ref.avail[o], old_dp = h.ref.dp[o], old_owner = h.ref.owner[o];
        const int p = __builtin_ctz(old_avail);
        h.upd_valid.write(true); h.upd_offset.write(o); h.upd_position.write(p);
        h.upd_vw.write(7); h.upd_slot.write(6);
        h.rd_offset.write(o); h.owner_offset.write(o);
        h.settle();
        chk(to_u32(h.available_word.read()) == old_avail, "available_word old during write");
        chk(h.dp_word.read() == old_dp, "dp_word old during write");
        chk(h.owner_slot.read() == old_owner, "owner_slot old during write");
        h.edge();
        h.idle();
        h.ref.update(o, p, 7, 6);
        h.settle();
        chk(to_u32(h.available_word.read()) == h.ref.avail[o], "available_word new after edge");
        chk(h.dp_word.read() == 7 && h.owner_slot.read() == 6, "dp_word/owner_slot new after edge");
        h.check_tables("after read-during-write");
    }

    // --- 6. random mix ---
    {
        std::mt19937 rng(20261021);
        for (int i = 0; i < 400; ++i) {
            const int kind = rng() % 10;
            const std::string tag = "random i=" + std::to_string(i);
            if (kind == 0) {
                h.walk(tag + " walk");
                h.check_reads(tag + " reads");
            } else if (kind <= 2) {
                h.seed(rng() % DEPTH, rng() % (1u << SLOT_BITS), tag + " seed");
            } else {
                const int o = rng() % DEPTH;
                // prefer a set bit when the row has one, else any position
                const uint32_t w = h.ref.avail[o];
                int p;
                if (w && rng() % 4) {
                    std::vector<int> set;
                    for (int q = 0; q < DMAX; ++q) if (w & (1u << q)) set.push_back(q);
                    p = set[rng() % set.size()];
                } else {
                    p = rng() % DMAX;
                }
                h.update(o, p, rng() % (INF + 1), rng() % (1u << SLOT_BITS), tag + " update");
            }
        }
        h.check_reads("after random mix");
    }

    // --- 7. final walk restores the image ---
    h.walk("final walk");
    h.check_reads("after final walk");
    for (int o = 0; o < DEPTH; ++o)
        chk(to_u32(h.dut.peek_available(o)) == image_row(o), "final image row " + std::to_string(o));

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
