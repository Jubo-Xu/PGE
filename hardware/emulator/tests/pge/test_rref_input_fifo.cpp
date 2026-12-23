// test_rref_input_fifo.cpp - unit test for RREFInputFIFO.
//
// Reference: a queue of expected beats and a waiting flag following the send
// rule in rref_input_fifo.hpp.  Every cycle the test pushes (or not), drives
// update_finish as the engine would, and compares valid, last, M, s_new,
// L_new, c_idx, slot, named and empty.  W=16, N_OBS=2, SLOT_BITS=3 (C=8),
// DEPTH = 4.  Checks rst, the bypass, waiting after a last beat, the empty
// last beat, in-order drain, a step at the 3-cycle spacing, clear while
// waiting, and 3000 random cycles.
#include <systemc>

#include <cstdint>
#include <deque>
#include <iostream>
#include <random>
#include <string>

#include "pge/rref_input_fifo.hpp"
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

constexpr int W = 16, N_OBS = 2, SLOT_BITS = 3, C = 8, DEPTH = 4;
bool named_ok = true;

Bits word(uint32_t v, int n) {
    Bits b(n);
    for (int i = 0; i < n; ++i) b[i] = (v >> i) & 1u;
    return b;
}
uint32_t value(const Bits& b) {
    uint32_t v = 0;
    for (std::size_t i = 0; i < b.size(); ++i) if (b[i]) v |= 1u << i;
    return v;
}

struct Beat {
    uint32_t M = 0, s_new = 0, L_new = 0, c_idx = 0, slot = 0;
    bool     last = false;
    bool operator==(const Beat& o) const {
        return M == o.M && s_new == o.s_new && L_new == o.L_new && c_idx == o.c_idx
               && slot == o.slot && last == o.last;
    }
};

// what the test drives in one cycle
struct Drive {
    bool     push = false, empty_last = false, update_finish = false, clear = false;
    uint32_t mask = 0, syndrome = 0, l = 0, c_idx = 0, slot = 0;
    bool     last = false;
};

struct Harness {
    emu::RREFInputFIFO dut;
    sc_clock            clk;
    sc_signal<bool>     rst, clear, push, push_last, push_empty_last, update_finish;
    sc_signal<Bits>     push_mask, push_syndrome, push_l_bits, push_c_idx;
    sc_signal<uint32_t> push_slot;
    sc_signal<bool>     valid, last, empty;
    sc_signal<Bits>     M, s_new, L_new, c_idx, named, push_named;
    sc_signal<uint32_t> slot;

    // the reference
    std::deque<Beat> q;
    bool             waiting = false;

    explicit Harness(const char* nm)
        : dut(nm, W, N_OBS, SLOT_BITS, C, DEPTH),
          clk("fifo_clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true) {
        dut.clk(clk); dut.rst(rst); dut.clear(clear);
        dut.push(push); dut.push_mask(push_mask); dut.push_syndrome(push_syndrome);
        dut.push_l_bits(push_l_bits); dut.push_c_idx(push_c_idx); dut.push_named(push_named); dut.push_last(push_last);
        dut.push_empty_last(push_empty_last); dut.push_slot(push_slot);
        dut.update_finish(update_finish);
        dut.valid(valid); dut.last(last); dut.M(M); dut.s_new(s_new);
        dut.L_new(L_new); dut.c_idx(c_idx); dut.named(named); dut.slot(slot); dut.empty(empty);
        push_mask.write(Bits(W)); push_syndrome.write(Bits(W));
        push_l_bits.write(Bits(N_OBS)); push_c_idx.write(Bits(C));
        push_named.write(Bits(emu::named_bits(C, SLOT_BITS)));
    }
    void settle() {
        for (int i = 0; i < 16 && sc_pending_activity_at_current_time(); ++i)
            sc_start(SC_ZERO_TIME);
    }
    void edge() { sc_start(10, SC_NS); }

    Beat read() const {
        // the slot list travels with c_idx: it must name the same slots every cycle
        if (!(emu::named_to_onehot(named.read(), C, SLOT_BITS, C) == c_idx.read())) {
            named_ok = false;
            std::cout << "  FAIL: named does not match c_idx\n";
        }
        Beat b;
        b.M = value(M.read()); b.s_new = value(s_new.read()); b.L_new = value(L_new.read());
        b.c_idx = value(c_idx.read()); b.slot = slot.read(); b.last = last.read();
        return b;
    }

    // one cycle: drive, compare with the reference, clock
    void cycle(const Drive& d, const std::string& what) {
        push.write(d.push); push_empty_last.write(d.empty_last); update_finish.write(d.update_finish);
        clear.write(d.clear);
        push_mask.write(word(d.mask, W)); push_syndrome.write(word(d.syndrome, W));
        push_l_bits.write(word(d.l, N_OBS)); push_c_idx.write(word(d.c_idx, C));
        push_named.write(emu::named_from_onehot(word(d.c_idx, C), C, SLOT_BITS));
        push_last.write(d.last); push_slot.write(d.slot);
        settle();

        const bool was_empty = q.empty();
        if (d.empty_last) {
            Beat b; b.c_idx = 1u << d.slot; b.slot = d.slot; b.last = true; q.push_back(b);
        } else if (d.push) {
            Beat b; b.M = d.mask; b.s_new = d.mask & d.syndrome; b.L_new = d.l;
            b.c_idx = d.c_idx; b.slot = d.slot; b.last = d.last; q.push_back(b);
        }
        const bool exp_valid = !q.empty() && !waiting;
        chk(valid.read() == exp_valid, what + ": valid");
        chk(empty.read() == was_empty, what + ": empty");
        if (exp_valid) {
            chk(read() == q.front(), what + ": beat");
        } else {
            chk(read() == Beat{}, what + ": outputs 0 while not valid");
        }
        if (exp_valid) { waiting = q.front().last; q.pop_front(); }
        if (d.update_finish) waiting = false;
        if (d.clear) { q.clear(); waiting = false; }   // the clear lands at the edge
        edge();
    }
    void idle(int n, const std::string& what) {
        for (int i = 0; i < n; ++i) cycle(Drive{}, what + " idle " + std::to_string(i));
    }
};

Drive winner(uint32_t mask, uint32_t syndrome, uint32_t l, uint32_t c_idx, bool last) {
    Drive d; d.push = true; d.mask = mask; d.syndrome = syndrome; d.l = l; d.c_idx = c_idx; d.last = last;
    return d;
}
Drive empty_last(uint32_t slot) { Drive d; d.empty_last = true; d.slot = slot; return d; }
Drive finish() { Drive d; d.update_finish = true; return d; }

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("fifo");

    // --- 1. rst ---
    h.rst.write(true); h.settle(); h.edge(); h.rst.write(false);
    h.settle();
    chk(!h.valid.read() && h.empty.read() && h.dut.peek_count() == 0 && !h.dut.peek_waiting(), "after rst");

    // --- 2. one winner, engine free ---
    h.cycle(winner(0x0035, 0xFF0F, 2, 0x08, false), "bypass winner");
    chk(h.dut.peek_count() == 0 && !h.dut.peek_waiting(), "bypass: nothing stored, not waiting");
    h.idle(1, "after bypass");

    // --- 3. a last beat sets waiting ---
    h.cycle(winner(0x0040, 0xFFFF, 1, 0x08, true), "last beat");
    chk(h.dut.peek_waiting() && h.dut.peek_count() == 0, "last beat: waiting");
    h.cycle(winner(0x0300, 0x0100, 3, 0x0C, false), "push while waiting");
    chk(h.dut.peek_count() == 1, "push while waiting: stored");
    h.idle(2, "waiting");
    h.cycle(finish(), "update_finish cycle");          // still refused this cycle
    chk(!h.dut.peek_waiting() && h.dut.peek_count() == 1, "after update_finish: free, entry kept");
    h.cycle(Drive{}, "cycle after update_finish");     // the stored beat goes out
    chk(h.dut.peek_count() == 0, "stored beat left");

    // --- 4. the empty last beat ---
    h.cycle(empty_last(5), "empty last beat");
    chk(h.dut.peek_waiting(), "empty last: waiting");
    h.cycle(finish(), "finish after empty last");
    h.idle(1, "after empty last");

    // --- 5. in-order drain ---
    h.cycle(winner(0x0001, 0xFFFF, 0, 0x01, true), "drain: open a transaction");
    for (int i = 0; i < DEPTH; ++i)
        h.cycle(winner(0x0010u << i, 0xFFFF, i & 3, 0x02, i == DEPTH - 1), "drain: fill " + std::to_string(i));
    chk(h.dut.peek_count() == DEPTH, "drain: full");
    h.cycle(finish(), "drain: update_finish");
    h.cycle(winner(0x8000, 0xFFFF, 1, 0x04, false), "drain: first leaves, a push goes behind");
    chk(h.dut.peek_count() == DEPTH, "drain: count unchanged on push + leave");
    h.cycle(Drive{}, "drain: second leaves");
    h.cycle(Drive{}, "drain: third leaves");
    h.cycle(Drive{}, "drain: fourth leaves (last)");
    chk(h.dut.peek_waiting() && h.dut.peek_count() == 1, "drain: waiting again, the late push still stored");
    h.cycle(finish(), "drain: finish 2");
    h.cycle(Drive{}, "drain: the late push leaves");
    chk(h.dut.peek_count() == 0 && h.empty.read(), "drain: empty");

    // --- 6. a step at the 3-cycle spacing, engine free ---
    for (int k = 0; k < DEPTH; ++k) {
        h.cycle(winner(0x0007u << (2 * k), 0x5555, k & 3, 0x20, k == DEPTH - 1), "step: winner " + std::to_string(k));
        chk(h.dut.peek_count() == 0, "step: passed straight through");
        if (k != DEPTH - 1) h.idle(2, "step: gap");
    }
    chk(h.dut.peek_waiting(), "step: waiting after the last winner");
    h.idle(3, "step: sweep");
    h.cycle(finish(), "step: finish");

    // --- 7. clear (shot_reset) while waiting with stored beats ---
    h.cycle(winner(0x0003, 0xFFFF, 1, 0x02, true), "clear: open a transaction");
    h.cycle(winner(0x0030, 0xFFFF, 2, 0x02, false), "clear: stored beat 1");
    h.cycle(winner(0x0300, 0xFFFF, 3, 0x02, true), "clear: stored beat 2");
    chk(h.dut.peek_waiting() && h.dut.peek_count() == 2, "clear: waiting with two stored");
    { Drive d; d.clear = true; h.cycle(d, "clear cycle (behaves normally)"); }
    chk(!h.dut.peek_waiting() && h.dut.peek_count() == 0 && h.empty.read(), "clear: empty, not waiting");
    h.cycle(winner(0x0005, 0xFFFF, 0, 0x04, false), "clear: next winner bypasses");
    chk(h.dut.peek_count() == 0, "clear: bypassed");
    { Drive d = winner(0x0050, 0xFFFF, 0, 0x04, true); d.clear = true; h.cycle(d, "clear with a bypassed last beat"); }
    chk(!h.dut.peek_waiting(), "clear beats the waiting set by the same cycle's beat");

    // --- 8. random ---
    std::mt19937 rng(20261023);
    int finish_in = -1;
    for (int t = 0; t < 3000; ++t) {
        Drive d;
        const int stored_after_send = int(h.q.size()) - ((!h.q.empty() && !h.waiting) ? 1 : 0);
        const bool can_push = stored_after_send < DEPTH || (h.q.empty() && !h.waiting);
        if (h.waiting) {
            if (finish_in < 0) finish_in = int(rng() % 6);
            if (finish_in == 0) { d.update_finish = true; finish_in = -1; } else --finish_in;
        }
        if (rng() % 40 == 0) { d.clear = true; finish_in = -1; }
        if (can_push && rng() % 3 == 0) {
            if (rng() % 5 == 0) { d.empty_last = true; d.slot = rng() % C; }
            else {
                d.push = true; d.mask = rng() & 0xFFFF; d.syndrome = rng() & 0xFFFF;
                d.l = rng() % 4; d.c_idx = 1u | (rng() % 256); d.last = rng() % 4 == 0;
                d.slot = rng() % C;   // every beat carries the slot
            }
        }
        h.cycle(d, "random " + std::to_string(t));
    }

    std::cout << (all_passed ? "PASS" : "FAIL") << " (" << n_checks << " checks)\n";
    return (all_passed && named_ok) ? 0 : 1;
}
