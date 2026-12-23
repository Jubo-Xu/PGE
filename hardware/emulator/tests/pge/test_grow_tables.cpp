// test_grow_tables.cpp - unit test for GrowTables.
//
// Reference: per-check available / dp / owner / has_available / owned /
// check_slot and per-slot merged_into arrays updated by grow_tables.hpp's
// rules; after every operation every peek and read port must match.  W=32,
// B=4, D=8, DMAX=5, VW_BITS=8, SLOT_BITS=3 (C=8), checks_per_fault=3; 40
// synthetic faults packed like the serializer.  Checks rst, seed + lookup,
// free updates, a merge chain (relabel, merged_into), old values in the write
// cycle and in T+1, shot_reset, and 400 random operations with partners taken
// from the lookup as FaultCheck would.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pge/grow_tables.hpp"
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

constexpr int W = 32, B = 4, D = 8, DMAX = 5, VW_BITS = 8, SLOT_BITS = 3, C = 8;
constexpr int CPF = 3, INDEX_BITS = 5, POS_BITS = 3;
constexpr int CHECKS_BITS = CPF * (1 + INDEX_BITS), POS_WORD_BITS = CPF * POS_BITS;
constexpr uint32_t INF = (1u << VW_BITS) - 1u;

uint32_t image_row(int b, int o) {
    if (o == 6) return 1u << 1;
    if (o == 7) return 0;
    uint32_t w = 0;
    for (int p = 0; p < DMAX; ++p)
        if ((o * 7 + p * 3 + b) % 5 < 3) w |= 1u << p;
    return w;
}
uint32_t image_check(uint32_t k) { return image_row(k % B, k / B); }

Bits word(uint32_t v, int width) {
    Bits b(width);
    for (int i = 0; i < width; ++i) b[i] = (v >> i) & 1u;
    return b;
}
uint32_t to_u32(const Bits& b) {
    uint32_t v = 0;
    for (std::size_t i = 0; i < b.size() && i < 32; ++i) if (b[i]) v |= 1u << i;
    return v;
}

// --- synthetic faults ---
struct Fault {
    std::vector<uint32_t> checks, positions;   // aligned; distinct banks
    Bits checks_word, positions_word;
    uint32_t mask = 0;
};

Fault make_fault(const std::vector<uint32_t>& checks, const std::vector<uint32_t>& positions) {
    Fault f;
    f.checks = checks; f.positions = positions;
    f.checks_word = Bits(CHECKS_BITS);
    f.positions_word = Bits(POS_WORD_BITS);
    for (std::size_t i = 0; i < checks.size(); ++i) {
        const std::size_t base = i * (1 + INDEX_BITS);
        f.checks_word[base] = 1;
        for (int j = 0; j < INDEX_BITS; ++j) f.checks_word[base + 1 + j] = (checks[i] >> j) & 1u;
        for (int j = 0; j < POS_BITS; ++j) f.positions_word[i * POS_BITS + j] = (positions[i] >> j) & 1u;
        f.mask |= 1u << checks[i];
    }
    return f;
}

std::vector<Fault> make_faults() {
    std::vector<Fault> fs;
    fs.push_back(make_fault({5}, {2}));                       // 0: one check (bank 1, offset 1)
    fs.push_back(make_fault({0, 9, 18}, {0, 1, 2}));          // 1: three banks (0,1,2)
    std::mt19937 rng(20261022);
    while (fs.size() < 40) {
        const int n = 1 + rng() % 3;
        std::vector<uint32_t> ks, ps;
        std::vector<bool> used(B, false);
        for (int i = 0; i < n; ++i) {
            uint32_t k;
            do { k = rng() % W; } while (used[k % B]);
            used[k % B] = true;
            ks.push_back(k); ps.push_back(rng() % DMAX);
        }
        fs.push_back(make_fault(ks, ps));
    }
    return fs;
}

// --- reference ---
struct Ref {
    uint32_t avail[W], dp[W], owner[W];
    bool     has_avail[W], owned[W];
    uint32_t check_slot[W], merged_into[C];   // check_slot: the live slot owning check k

    // the row of slot c: every owned check whose slot number is c
    uint32_t row_of(int c) const {
        uint32_t r = 0;
        for (int k = 0; k < W; ++k) if (owned[k] && check_slot[k] == uint32_t(c)) r |= 1u << k;
        return r;
    }

    void walk() {
        for (int k = 0; k < W; ++k) {
            avail[k] = image_check(k); dp[k] = INF; owner[k] = 0;
            has_avail[k] = avail[k] != 0; owned[k] = false;
        }
        for (int c = 0; c < C; ++c) merged_into[c] = c;
    }
    void seed(uint32_t k, uint32_t s) {
        dp[k] = 0; owner[k] = s; owned[k] = true; check_slot[k] = s;
    }
    void update(const Fault& f, uint32_t vw, uint32_t s, uint32_t partners) {
        for (int k = 0; k < W; ++k)       // merge = relabel, on the state before this update
            if (owned[k] && (partners & (1u << check_slot[k]))) check_slot[k] = s;
        for (std::size_t i = 0; i < f.checks.size(); ++i) {
            const uint32_t k = f.checks[i];
            avail[k] &= ~(1u << f.positions[i]);
            if (vw < dp[k]) dp[k] = vw;
            owner[k] = s;
            has_avail[k] = avail[k] != 0;
            owned[k] = true;
            check_slot[k] = s;
        }
        for (int c = 0; c < C; ++c)
            if (partners & (1u << merged_into[c])) merged_into[c] = s;
    }
    void lookup(const Fault& f, bool valid[B], uint32_t slot[B]) const {
        for (int b = 0; b < B; ++b) { valid[b] = false; slot[b] = 0; }
        for (uint32_t k : f.checks) {
            const int b = k % B;
            valid[b] = owned[k];
            slot[b] = owned[k] ? merged_into[owner[k]] : 0;
        }
    }
    uint32_t has_avail_word() const { uint32_t w = 0; for (int k = 0; k < W; ++k) if (has_avail[k]) w |= 1u << k; return w; }
    uint32_t owned_word() const     { uint32_t w = 0; for (int k = 0; k < W; ++k) if (owned[k])     w |= 1u << k; return w; }
    bool live(uint32_t s) const { return merged_into[s] == s; }
};

// --- harness ---
struct Harness {
    sc_clock clk;
    sc_signal<bool> rst, shot_reset, walk_busy;
    sc_vector<sc_signal<uint32_t>> rd_offset, dp_word, entry_slot;      // lookup: per fault-word entry
    sc_vector<sc_signal<Bits>>     available_word;
    sc_vector<sc_signal<bool>>     entry_valid;

    // per-bank view of the per-entry lookup: owner_valid[b].read() = the answer
    // of the entry whose check is in bank b
    std::vector<uint32_t> cur_checks;   // the checks of the words on the inputs
    struct Value { uint32_t v; uint32_t read() const { return v; } };
    struct BankView {
        const Harness* h; bool want_valid;
        Value operator[](int b) const {
            for (std::size_t i = 0; i < h->cur_checks.size(); ++i)
                    if (int(h->cur_checks[i] % B) == b)
                        return Value{want_valid ? uint32_t(h->entry_valid[i].read()) : h->entry_slot[i].read()};
            return Value{0};
        }
    };
    BankView owner_valid{this, true}, owner_slot{this, false};
    sc_signal<uint32_t> slot, seed_check, seed_slot, upd_vw;
    sc_signal<Bits>     cluster_row, has_available, owned_checks, winner_mask;
    sc_signal<bool>     seed_valid, upd_valid;
    sc_signal<Bits>     winner_checks, winner_positions, upd_named;
    emu::GrowTables dut;
    Ref ref{};
    std::vector<Fault> faults;

    Harness(const char* nm)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          rd_offset("rd_offset", B), dp_word("dp_word", B), entry_slot("entry_slot", CPF),
          available_word("available_word", B), entry_valid("entry_valid", CPF),
          dut(nm, W, B, DMAX, VW_BITS, SLOT_BITS, C, CPF, INDEX_BITS, POS_BITS),
          faults(make_faults()) {
        dut.clk(clk); dut.rst(rst); dut.shot_reset(shot_reset); dut.walk_busy(walk_busy);
        for (int b = 0; b < B; ++b) {
            dut.rd_offset[b](rd_offset[b]); dut.available_word[b](available_word[b]);
            dut.dp_word[b](dp_word[b]);
        }
        for (int i = 0; i < CPF; ++i) {
            dut.owner_valid[i](entry_valid[i]); dut.owner_slot[i](entry_slot[i]);
        }
        dut.slot(slot); dut.cluster_row(cluster_row);
        dut.has_available(has_available); dut.owned_checks(owned_checks);
        dut.seed_valid(seed_valid); dut.seed_check(seed_check); dut.seed_slot(seed_slot);
        dut.winner_checks(winner_checks); dut.winner_positions(winner_positions);
        dut.winner_mask(winner_mask);
        dut.upd_valid(upd_valid); dut.upd_vw(upd_vw); dut.upd_named(upd_named);

        for (int b = 0; b < B; ++b) {
            std::vector<Bits> img;
            for (int o = 0; o < D; ++o) img.push_back(word(image_row(b, o), DMAX));
            dut.load_bank_image(b, img);
        }
        uint32_t ha = 0;
        for (int k = 0; k < W; ++k) if (image_check(k)) ha |= 1u << k;
        dut.load_has_available_image(word(ha, W));
        idle();
        drive_words(faults[2]);   // junk words on the lookup inputs from the start
        upd_named.write(Bits(emu::named_bits(CPF + 1, SLOT_BITS)));
    }
    void settle() {
        for (int i = 0; i < 16 && sc_pending_activity_at_current_time(); ++i)
            sc_start(SC_ZERO_TIME);
    }
    void edge() { sc_start(10, SC_NS); }
    void idle() {
        rst.write(false); shot_reset.write(false);
        seed_valid.write(false); upd_valid.write(false);
    }
    void drive_words(const Fault& f) {
        cur_checks = f.checks;
        winner_checks.write(f.checks_word);
        winner_positions.write(f.positions_word);
    }

    // every stored value vs the reference
    void expect_tables(const std::string& tag) {
        for (int k = 0; k < W; ++k) {
            const int b = k % B, o = k / B;
            const std::string t = tag + " k=" + std::to_string(k);
            chk(to_u32(dut.peek_available(b, o)) == ref.avail[k], t + ": available");
            chk(dut.peek_dp(b, o) == ref.dp[k], t + ": dp");
            chk(dut.peek_owner(b, o) == ref.owner[k], t + ": owner");
        }
        chk(to_u32(dut.peek_has_available()) == ref.has_avail_word(), tag + ": has_available");
        chk(to_u32(dut.peek_owned_checks()) == ref.owned_word(), tag + ": owned_checks");
        for (int c = 0; c < C; ++c) {
            chk(to_u32(dut.peek_cluster_checks(c)) == ref.row_of(c), tag + ": row " + std::to_string(c));
            chk(dut.peek_merged_into(c) == ref.merged_into[c], tag + ": merged_into " + std::to_string(c));
        }
    }
    // every read port vs the reference
    void expect_reads(const std::string& tag) {
        for (int o = 0; o < D; ++o) {
            for (int b = 0; b < B; ++b) rd_offset[b].write(o);
            settle();
            for (int b = 0; b < B; ++b) {
                const uint32_t k = o * B + b;
                const std::string t = tag + " k=" + std::to_string(k);
                chk(to_u32(available_word[b].read()) == ref.avail[k], t + ": available_word");
                chk(dp_word[b].read() == ref.dp[k], t + ": dp_word");
            }
        }
        const uint32_t keep = slot.read();
        for (int c = 0; c < C; ++c) {
            slot.write(c); settle();
            chk(to_u32(cluster_row.read()) == ref.row_of(c), tag + ": cluster_row " + std::to_string(c));
        }
        slot.write(keep); settle();
        chk(to_u32(has_available.read()) == ref.has_avail_word(), tag + ": has_available out");
        chk(to_u32(owned_checks.read()) == ref.owned_word(), tag + ": owned_checks out");
    }
    void expect_all(const std::string& tag) { expect_tables(tag); expect_reads(tag); }

    // lookup outputs for the words on the inputs
    void expect_lookup(const Fault& f, const std::string& tag) {
        bool v[B]; uint32_t s[B];
        ref.lookup(f, v, s);
        for (int b = 0; b < B; ++b) {
            chk(owner_valid[b].read() == v[b], tag + ": owner_valid[" + std::to_string(b) + "]");
            chk(owner_slot[b].read() == s[b], tag + ": owner_slot[" + std::to_string(b) + "]");
        }
        chk(to_u32(winner_mask.read()) == f.mask, tag + ": winner_mask");
    }
    void lookup(const Fault& f, const std::string& tag) {
        drive_words(f); settle();
        expect_lookup(f, tag);
    }

    // seed: one cycle, visible the next
    void seed(uint32_t k, uint32_t s, const std::string& tag) {
        seed_valid.write(true); seed_check.write(k); seed_slot.write(s);
        edge();
        idle();
        ref.seed(k, s);
        expect_all(tag);
    }

    // update: command in T, applied in T+1, visible in T+2; partners = what
    // FaultCheck would send (the caller decides)
    void update(const Fault& f, uint32_t vw, uint32_t s, uint32_t partners, const std::string& tag) {
        drive_words(f);
        slot.write(s); upd_valid.write(true); upd_vw.write(vw);
        upd_named.write(emu::named_from_onehot(word(partners, C), CPF + 1, SLOT_BITS));
        settle();
        expect_lookup(f, tag + " (lookup in T)");
        edge();                                   // end of T: captured
        idle();
        drive_words(faults[3]);                   // junk words in T+1
        settle();
        expect_tables(tag + " (old in T+1)");
        lookup(faults[3], tag + " (lookup in T+1 sees old)");
        edge();                                   // end of T+1: applied
        ref.update(f, vw, s, partners);
        expect_all(tag);
    }

    // shot_reset: the walk, exactly D cycles busy
    void walk(const std::string& tag) {
        shot_reset.write(true);
        settle();
        chk(walk_busy.read(), tag + ": busy in the start cycle");
        edge();
        idle();
        for (int i = 1; i < D; ++i) {
            settle();
            chk(walk_busy.read(), tag + ": busy in cycle " + std::to_string(i));
            edge();
        }
        settle();
        chk(!walk_busy.read(), tag + ": not busy after D cycles");
        ref.walk();
        expect_all(tag);
    }
};

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    Harness h("gt");
    const std::vector<Fault>& F = h.faults;

    // --- 1. rst alone restores everything ---
    h.rst.write(true);
    h.edge();
    h.idle();
    for (int i = 0; i < D; ++i) {
        h.settle();
        chk(h.walk_busy.read(), "after rst: busy in cycle " + std::to_string(i));
        h.edge();
    }
    h.settle();
    chk(!h.walk_busy.read(), "after rst: not busy after D cycles");
    h.ref.walk();
    h.expect_all("after rst");

    // --- 2. seed into slot 0 and look it up ---
    h.seed(5, 0, "seed check 5 into slot 0");
    h.lookup(F[0], "lookup fault 0 after seed");   // fault 0 = check 5 only
    chk(h.owner_valid[1].read() && h.owner_slot[1].read() == 0, "slot 0 is a legal owner");

    // --- 3. free updates on slot 0 ---
    h.update(F[1], 20, 0, 0, "update fault 1 vw 20");
    h.update(F[1], 10, 0, 0, "update fault 1 vw 10");
    h.update(F[1], 15, 0, 0, "update fault 1 vw 15");
    chk(h.dut.peek_dp(0, 0) == 10 && h.dut.peek_dp(1, 2) == 10 && h.dut.peek_dp(2, 4) == 10,
        "dp keeps the minimum on all three checks");
    {
        // clear the remaining bits of check 0 one at a time: has_available drops on the last
        uint32_t w = h.ref.avail[0];
        while (w) {
            const int p = __builtin_ctz(w);
            h.update(make_fault({0}, {uint32_t(p)}), 50, 0, 0, "clear check 0 bit " + std::to_string(p));
            w &= ~(1u << p);
        }
        chk(!h.ref.has_avail[0] && !(to_u32(h.dut.peek_has_available()) & 1u), "has_available[0] dropped");
    }
    for (int c = 0; c < C; ++c) chk(h.dut.peek_merged_into(c) == uint32_t(c), "merged_into untouched by free updates");

    // --- 4. merge chain ---
    h.seed(14, 1, "seed check 14 into slot 1");    // bank 2, offset 3
    h.seed(23, 2, "seed check 23 into slot 2");    // bank 3, offset 5
    {
        // a fault touching check 14 (owned by 1) and check 5 (owned by 0)
        const Fault f = make_fault({5, 14}, {1, 0});
        h.lookup(f, "lookup before merge 1 into 0");
        chk(h.owner_slot[2].read() == 1, "check 14 owned by slot 1");
        h.update(f, 7, 0, 1u << 1, "merge 1 into 0");
        chk(h.dut.peek_merged_into(1) == 0, "merged_into[1] = 0");
        chk((to_u32(h.dut.peek_cluster_checks(0)) & (1u << 14)) != 0, "row 0 holds row 1");
        h.lookup(f, "lookup after merge 1 into 0");
        chk(h.owner_slot[2].read() == 0, "stored owner 1 answers live slot 0");
    }
    {
        // grow slot 2 with a fault touching check 9 (owned by 0) and check 23 (own)
        const Fault f = make_fault({9, 23}, {3, 2});
        h.lookup(f, "lookup before merge 0 into 2");
        chk(h.owner_slot[1].read() == 0 && h.owner_slot[3].read() == 2, "owners before merge 0 into 2");
        h.update(f, 9, 2, 1u << 0, "merge 0 (with 1) into 2");
        chk(h.dut.peek_merged_into(0) == 2 && h.dut.peek_merged_into(1) == 2, "merged_into 0 and 1 = 2");
        const uint32_t r2 = to_u32(h.dut.peek_cluster_checks(2));
        chk((r2 & (1u << 14)) && (r2 & (1u << 5)) && (r2 & (1u << 23)), "row 2 holds rows 0 and 1");
        h.lookup(make_fault({14}, {0}), "lookup check 14 after the chain");
        chk(h.owner_slot[2].read() == 2, "stored owner 1 answers live slot 2");
    }

    // --- 5. old values during the write cycle (also inside update()) ---
    {
        const Fault f = make_fault({12}, {0});    // bank 0, offset 3: unowned so far
        h.lookup(f, "lookup unowned check 12");
        chk(!h.owner_valid[0].read() && h.owner_slot[0].read() == 0, "unowned check answers 0, 0");
        h.update(f, 3, 2, 0, "absorb check 12 into slot 2");
        h.lookup(f, "lookup check 12 after absorb");
        chk(h.owner_valid[0].read() && h.owner_slot[0].read() == 2, "check 12 now owned by 2");
    }

    // --- 6. shot_reset mid-shot ---
    h.walk("shot_reset walk");

    // --- 7. random mix ---
    {
        std::mt19937 rng(20261022);
        uint32_t next_slot = 0;
        for (int i = 0; i < 400; ++i) {
            const std::string tag = "random i=" + std::to_string(i);
            const int kind = rng() % 20;
            if (kind == 0) {
                h.walk(tag + " walk");
                next_slot = 0;
            } else if (kind <= 4 && next_slot < C) {
                std::vector<uint32_t> free;
                for (int k = 0; k < W; ++k) if (!h.ref.owned[k]) free.push_back(k);
                if (free.empty()) continue;
                h.seed(free[rng() % free.size()], next_slot, tag + " seed");
                ++next_slot;
            } else if (next_slot > 0) {
                // a live, seeded slot grows a random fault
                std::vector<uint32_t> live;
                for (uint32_t s = 0; s < next_slot; ++s) if (h.ref.live(s)) live.push_back(s);
                const uint32_t s = live[rng() % live.size()];
                const Fault& f = F[rng() % F.size()];
                h.lookup(f, tag + " lookup");
                uint32_t partners = 0;
                for (int b = 0; b < B; ++b)
                    if (h.owner_valid[b].read() && h.owner_slot[b].read() != s)
                        partners |= 1u << h.owner_slot[b].read();
                h.update(f, rng() % INF, s, partners, tag + " update");
            }
        }
        h.expect_all("after random mix");
    }

    std::cout << n_checks << " checks, " << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
