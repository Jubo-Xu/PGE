// test_bank_addr_gen.cpp - unit test for BankAddrGen.
//
// At the 16 x 40 geometry: empty mask, a single bit, the lowest set offset per
// bank, the stage 1 shape (<= 1 bit per bank in one eval), next_mask = mask
// minus the emitted bits, iteration over next_mask enumerating every bit once
// in max-popcount-per-bank steps (stage 3's use), and the construction /
// width errors.
#include <systemc>

#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "pge/rref/bank_addr_gen.hpp"
#include "signals.hpp"

using emu::BankAddrGen;
using emu::BankAddrs;
using emu::Bits;

namespace {

bool ok = true;

void chk(bool cond, const std::string& what) {
    if (!cond) {
        ok = false;
        std::cout << "  FAIL: " << what << "\n";
    }
}

Bits mask_from(int width, const std::vector<int>& idx) {
    Bits m(width);
    for (int i : idx) m[i] = 1;
    return m;
}

std::set<int> set_bits(const Bits& b) {
    std::set<int> s;
    for (std::size_t i = 0; i < b.size(); ++i)
        if (b[i]) s.insert(static_cast<int>(i));
    return s;
}

// Reference: for each bank, the lowest set offset (-1 if the bank is empty).
std::vector<int> ref_lowest(const Bits& m, int banks, int depth) {
    std::vector<int> low(banks, -1);
    for (int b = 0; b < banks; ++b)
        for (int j = 0; j < depth; ++j)
            if (m[j * banks + b]) { low[b] = j; break; }
    return low;
}

// One eval, checked against the reference; returns the emitted indices.
std::vector<int> check_eval(const BankAddrGen& g, const Bits& m,
                            const std::string& tag) {
    const int B = g.banks(), D = g.depth();
    BankAddrs a = g.eval(m);
    std::vector<int> low = ref_lowest(m, B, D);
    std::vector<int> emitted;

    for (int b = 0; b < B; ++b) {
        chk((a.en[b] != 0) == (low[b] >= 0), tag + ": en matches bank occupancy");
        if (!a.en[b]) {
            chk(a.addr[b] == 0, tag + ": addr zero on a disabled bank");
            continue;
        }
        chk(a.addr[b] == low[b], tag + ": addr is the LOWEST set offset");
        emitted.push_back(a.addr[b] * B + b);
    }

    // next_mask must be exactly mask minus the emitted bits.
    Bits expect(g.width());
    for (int i = 0; i < g.width(); ++i) expect[i] = m[i];
    for (int i : emitted) expect[i] = 0;
    chk(a.next_mask == expect, tag + ": next_mask is mask minus the emitted bits");

    return emitted;
}

}  // namespace

int sc_main(int, char*[]) {
    static constexpr int B = 16, D = 40;      // the real PGE geometry
    const int W = B * D;
    BankAddrGen g(B, D);

    // --- 1. empty mask: the invalid-transaction path is a no-op ---
    {
        BankAddrs a = g.eval(Bits(W));
        chk(a.en == Bits(B), "empty mask -> en all zero");
        chk(a.next_mask == Bits(W), "empty mask -> next_mask all zero");
        for (int b = 0; b < B; ++b) chk(a.addr[b] == 0, "empty mask -> addr zero");
    }

    // --- 2. a single set bit lands in the right bank at the right offset ---
    for (int idx : {0, 1, 15, 16, 17, 100, 639}) {
        BankAddrs a = g.eval(mask_from(W, {idx}));
        const int bank = idx % B, off = idx / B;
        for (int b = 0; b < B; ++b)
            chk((a.en[b] != 0) == (b == bank),
                "single bit " + std::to_string(idx) + ": only its bank enabled");
        chk(a.addr[bank] == off,
            "single bit " + std::to_string(idx) + ": offset = idx / banks");
        chk(a.next_mask == Bits(W),
            "single bit " + std::to_string(idx) + ": next_mask empty");
    }

    // --- 3. addr is the LOWEST offset, not merely a set one ---
    {
        // bank 3 holds offsets 5, 12 and 30; the answer must be 5.
        Bits m = mask_from(W, {5 * B + 3, 12 * B + 3, 30 * B + 3});
        BankAddrs a = g.eval(m);
        chk(a.addr[3] == 5, "lowest-set-offset wins over later ones");
        chk(a.next_mask[5 * B + 3] == 0, "the emitted bit is cleared");
        chk(a.next_mask[12 * B + 3] == 1 && a.next_mask[30 * B + 3] == 1,
            "later bits in the same bank survive");
    }

    // --- 4 & 5. Stage 1 shape: <=1 bit per bank resolves in one eval ---
    {
        std::mt19937 rng(20260816);
        for (int trial = 0; trial < 200; ++trial) {
            std::vector<int> idx;
            for (int b = 0; b < B; ++b)
                if (rng() % 3)                       // ~2/3 of banks occupied
                    idx.push_back(int(rng() % D) * B + b);
            Bits m = mask_from(W, idx);
            std::vector<int> emitted = check_eval(g, m, "stage1 shape");
            BankAddrs a = g.eval(m);
            chk(a.next_mask == Bits(W),
                "stage1 shape: one eval clears everything");
            chk(std::set<int>(emitted.begin(), emitted.end()) == set_bits(m),
                "stage1 shape: a single eval emits the whole mask");
        }
    }

    // --- 6. iteration enumerates every set bit exactly once ---
    {
        std::mt19937 rng(777);
        for (int trial = 0; trial < 100; ++trial) {
            // Dense masks, so banks hold many bits and the sweep really iterates.
            Bits m(W);
            for (int i = 0; i < W; ++i) m[i] = (rng() % 100) < 40;
            const std::set<int> want = set_bits(m);

            // Expected step count: the deepest bank's population.
            int expect_steps = 0;
            for (int b = 0; b < B; ++b) {
                int pop = 0;
                for (int j = 0; j < D; ++j) pop += m[j * B + b] ? 1 : 0;
                if (pop > expect_steps) expect_steps = pop;
            }

            std::vector<int> got;
            Bits cur = m;
            int steps = 0;
            while (true) {
                std::vector<int> e = check_eval(g, cur, "iteration");
                if (e.empty()) break;
                got.insert(got.end(), e.begin(), e.end());
                cur = g.eval(cur).next_mask;
                if (++steps > D + 1) { chk(false, "iteration terminates"); break; }
            }

            chk(steps == expect_steps, "iteration takes max-popcount-per-bank steps");
            chk(got.size() == want.size(), "iteration emits each bit exactly once");
            chk(std::set<int>(got.begin(), got.end()) == want,
                "iteration emits exactly the mask's bits");
            chk(cur == Bits(W), "iteration ends with an empty residual");
        }
    }

    // --- 7. construction and width errors ---
    {
        bool threw = false;
        try { BankAddrGen bad(12, 40); } catch (const std::invalid_argument&) { threw = true; }
        chk(threw, "non-power-of-two banks rejected");

        threw = false;
        try { g.eval(Bits(W - 1)); } catch (const std::invalid_argument&) { threw = true; }
        chk(threw, "mask width mismatch rejected");
    }

    std::cout << (ok ? "test_bank_addr_gen: PASS\n" : "test_bank_addr_gen: FAIL\n");
    return ok ? 0 : 1;
}
