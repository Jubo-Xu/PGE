// test_fault_check.cpp - unit test for FaultCheck.
//
// Reference: a plain function of the same inputs following fault_check.hpp.
// Every case drives the inputs, settles and compares all outputs (and the
// named slot list against c_idx / partners).  B=4, SLOT_BITS=3 (C=8), N_OBS=2,
// ROUND_BITS=4.  Directed cases: valid / found low, own cluster only, foreign
// partners, future winner, ready == current, paused partners (max unpause
// round), slot 0 and C-1; then 2000 random input sets.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/fault_check.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;
int  n_checks = 0;
void chk(bool c, const std::string& what) {
    ++n_checks;
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

constexpr int B = 4, SLOT_BITS = 3, C = 8, N_OBS = 2, ROUND_BITS = 4;
constexpr int INFO_BITS = N_OBS + ROUND_BITS;
bool all_passed_named = true;

Bits word(uint32_t v, int n) {
    Bits b(n);
    for (int i = 0; i < n; ++i) b[i] = (v >> i) & 1u;
    return b;
}

// one input set
struct In {
    bool     valid = false, found = false;
    uint32_t l = 0, ready = 0;          // the fault_info fields
    bool     owner_valid[B] = {};
    uint32_t owner_slot[B] = {};
    uint32_t slot = 0, current_round = 0;
    bool     paused[C] = {};
    uint32_t unpause_round[C] = {};
};

// one output set
struct Out {
    bool     future = false, absorb = false, pause_valid = false;
    Bits     partners{C}, c_idx{C}, l_bits{N_OBS};
    uint32_t pause_round = 0;
    bool operator==(const Out& o) const {
        return future == o.future && absorb == o.absorb && pause_valid == o.pause_valid &&
               partners == o.partners && c_idx == o.c_idx && l_bits == o.l_bits &&
               pause_round == o.pause_round;
    }
};

Out ref(const In& in) {
    Out o;
    if (!in.valid || !in.found) return o;
    if (in.ready > in.current_round) {
        o.future = true; o.pause_valid = true; o.pause_round = in.ready;
        return o;
    }
    o.absorb = true;
    o.l_bits = word(in.l, N_OBS);
    for (int b = 0; b < B; ++b)
        if (in.owner_valid[b] && in.owner_slot[b] != in.slot) o.partners[in.owner_slot[b]] = 1;
    o.c_idx = o.partners;
    o.c_idx[in.slot] = 1;
    for (int c = 0; c < C; ++c)
        if (o.partners[c] && in.paused[c]) {
            o.pause_valid = true;
            if (in.unpause_round[c] > o.pause_round) o.pause_round = in.unpause_round[c];
        }
    return o;
}

struct Harness {
    emu::FaultCheck dut;
    sc_signal<bool>     winner_valid, winner_found;
    sc_signal<Bits>     winner_info;
    sc_vector<sc_signal<bool>>     owner_valid;
    sc_vector<sc_signal<uint32_t>> owner_slot;
    sc_signal<uint32_t> slot, current_round;
    sc_vector<sc_signal<bool>>     paused;
    sc_vector<sc_signal<uint32_t>> unpause_round;
    sc_signal<bool>     future, absorb, pause_valid;
    sc_signal<Bits>     partners, c_idx, l_bits, named;
    sc_signal<uint32_t> pause_round;

    explicit Harness(const char* nm)
        : dut(nm, B, SLOT_BITS, C, N_OBS, ROUND_BITS),
          owner_valid("ov", B), owner_slot("os", B), paused("pa", C), unpause_round("ur", C) {
        dut.winner_valid(winner_valid); dut.winner_found(winner_found);
        dut.winner_info(winner_info);
        for (int b = 0; b < B; ++b) { dut.owner_valid[b](owner_valid[b]); dut.owner_slot[b](owner_slot[b]); }
        dut.slot(slot); dut.current_round(current_round);
        for (int c = 0; c < C; ++c) { dut.paused[c](paused[c]); dut.unpause_round[c](unpause_round[c]); }
        dut.future(future); dut.absorb(absorb); dut.partners(partners); dut.c_idx(c_idx); dut.named(named);
        dut.l_bits(l_bits); dut.pause_valid(pause_valid); dut.pause_round(pause_round);
        winner_info.write(Bits(INFO_BITS));
    }
    void settle() {
        for (int i = 0; i < 16 && sc_pending_activity_at_current_time(); ++i)
            sc_start(SC_ZERO_TIME);
    }
    void drive(const In& in) {
        winner_valid.write(in.valid); winner_found.write(in.found);
        winner_info.write(word(in.l | (in.ready << N_OBS), INFO_BITS));
        for (int b = 0; b < B; ++b) { owner_valid[b].write(in.owner_valid[b]); owner_slot[b].write(in.owner_slot[b]); }
        slot.write(in.slot); current_round.write(in.current_round);
        for (int c = 0; c < C; ++c) { paused[c].write(in.paused[c]); unpause_round[c].write(in.unpause_round[c]); }
        settle();
    }
    Out read() const {
        // the slot list must name exactly the slots of c_idx, and its first B
        // entries exactly the partners
        if (!(emu::named_to_onehot(named.read(), B + 1, SLOT_BITS, C) == c_idx.read())) {
            all_passed_named = false;
            std::cout << "  FAIL: named does not match c_idx\n";
        }
        if (!(emu::named_to_onehot(named.read(), B, SLOT_BITS, C) == partners.read())) {
            all_passed_named = false;
            std::cout << "  FAIL: named partner entries do not match partners\n";
        }
        Out o;
        o.future = future.read(); o.absorb = absorb.read(); o.pause_valid = pause_valid.read();
        o.partners = partners.read(); o.c_idx = c_idx.read(); o.l_bits = l_bits.read();
        o.pause_round = pause_round.read();
        return o;
    }
    void run(const In& in, const std::string& what) {
        drive(in);
        const Out got = read(), exp = ref(in);
        chk(got == exp, what);
        if (!(got == exp))
            std::cout << "    future " << got.future << "/" << exp.future
                      << " absorb " << got.absorb << "/" << exp.absorb
                      << " partners " << got.partners << "/" << exp.partners
                      << " c_idx " << got.c_idx << "/" << exp.c_idx
                      << " l_bits " << got.l_bits << "/" << exp.l_bits
                      << " pause " << got.pause_valid << ":" << got.pause_round
                      << "/" << exp.pause_valid << ":" << exp.pause_round << "\n";
    }
};

// an absorbed winner on slot 3, round 2, with owners on banks 0..2
In base() {
    In in;
    in.valid = true; in.found = true; in.l = 2; in.ready = 1;
    in.slot = 3; in.current_round = 2;
    in.owner_valid[0] = true; in.owner_slot[0] = 2;
    in.owner_valid[1] = true; in.owner_slot[1] = 2;
    in.owner_valid[2] = true; in.owner_slot[2] = 5;
    in.owner_valid[3] = false; in.owner_slot[3] = 7;   // unowned: must be ignored
    return in;
}

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("fc");

    // --- 1. winner_valid low ---
    { In in = base(); in.valid = false; in.paused[2] = true; in.unpause_round[2] = 9;
      h.run(in, "valid low: all outputs 0");
      chk(!h.absorb.read() && !h.pause_valid.read() && !h.partners.read().any() &&
          !h.c_idx.read().any() && !h.l_bits.read().any() && h.pause_round.read() == 0,
          "valid low: explicit zeros"); }

    // --- 2. found low ---
    { In in = base(); in.found = false; h.run(in, "found low: all outputs 0");
      chk(!h.absorb.read() && !h.c_idx.read().any(), "found low: explicit zeros"); }

    // --- 3. own cluster only ---
    { In in = base(); for (int b = 0; b < B; ++b) in.owner_slot[b] = 3;
      h.run(in, "own cluster only");
      chk(h.absorb.read() && !h.partners.read().any() && h.c_idx.read() == word(1u << 3, C) &&
          h.l_bits.read() == word(2, N_OBS), "own cluster only: explicit values"); }

    // --- 4. foreign partners ---
    { In in = base(); h.run(in, "foreign partners {2,5}");
      chk(h.partners.read() == word((1u << 2) | (1u << 5), C) &&
          h.c_idx.read() == word((1u << 2) | (1u << 3) | (1u << 5), C) && !h.pause_valid.read(),
          "foreign partners: explicit values"); }

    // --- 5. future ---
    { In in = base(); in.ready = 3; in.paused[2] = true; in.unpause_round[2] = 9;
      h.run(in, "future winner");
      chk(h.future.read() && !h.absorb.read() && h.pause_valid.read() && h.pause_round.read() == 3 &&
          !h.partners.read().any() && !h.c_idx.read().any() && !h.l_bits.read().any(),
          "future: pause_round = ready_round, nothing else"); }

    // --- 6. ready_round == current_round ---
    { In in = base(); in.ready = 2; h.run(in, "ready == current is absorbed");
      chk(h.absorb.read() && !h.future.read(), "ready == current: explicit"); }

    // --- 7. paused partners ---
    { In in = base(); in.paused[2] = true; in.unpause_round[2] = 4;
      h.run(in, "one paused partner");
      chk(h.pause_valid.read() && h.pause_round.read() == 4, "one paused partner: its round"); }
    { In in = base(); in.paused[2] = true; in.unpause_round[2] = 4;
      in.paused[5] = true; in.unpause_round[5] = 6;
      h.run(in, "two paused partners"); chk(h.pause_round.read() == 6, "two paused: the max"); }
    { In in = base(); in.paused[6] = true; in.unpause_round[6] = 9;
      h.run(in, "paused non-partner"); chk(!h.pause_valid.read(), "paused non-partner ignored"); }
    { In in = base(); in.paused[3] = true; in.unpause_round[3] = 9;
      h.run(in, "paused own slot"); chk(!h.pause_valid.read(), "paused own slot ignored"); }

    // --- 8. slot 0 and slot C-1 ---
    { In in = base(); in.slot = 0; in.owner_slot[1] = 0; h.run(in, "slot 0");
      chk(h.c_idx.read() == word((1u << 0) | (1u << 2) | (1u << 5), C), "slot 0: one-hot"); }
    { In in = base(); in.slot = C - 1; in.owner_slot[2] = C - 1; h.run(in, "slot C-1");
      chk(h.c_idx.read() == word((1u << 2) | (1u << (C - 1)), C), "slot C-1: one-hot"); }

    // --- 9. random ---
    std::mt19937 rng(20261023);
    for (int t = 0; t < 2000; ++t) {
        In in;
        in.valid = rng() % 8 != 0; in.found = rng() % 8 != 0;
        in.l = rng() % (1u << N_OBS); in.ready = rng() % (1u << ROUND_BITS);
        in.slot = rng() % C; in.current_round = rng() % (1u << ROUND_BITS);
        for (int b = 0; b < B; ++b) { in.owner_valid[b] = rng() % 2; in.owner_slot[b] = rng() % C; }
        for (int c = 0; c < C; ++c) { in.paused[c] = rng() % 3 == 0; in.unpause_round[c] = rng() % (1u << ROUND_BITS); }
        h.run(in, "random " + std::to_string(t));
    }

    std::cout << (all_passed ? "PASS" : "FAIL") << " (" << n_checks << " checks)\n";
    return (all_passed && all_passed_named) ? 0 : 1;
}
