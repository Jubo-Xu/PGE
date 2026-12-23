// test_stage1_merge_extend.cpp - unit test for Stage1MergeExtend.
//
// Stage 1 drives a real BankedRAM on shared signals.  Reference: a plain C++
// shadow of M_T and det_mask with the same formulas (Ref).  The extension is
// checked through the read path: checks are reused across transactions, so a
// column that was new once is read later.  Directed cases on a 4 x 4 geometry
// (reset, n = 1, n = m, short after full, the same new check in two beats,
// merge, in_valid gap, an old check on the last beat), then random
// transactions at 16 x 40 with the c_idx closure rule and live slots.
#include <systemc>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "lib/banked_ram.hpp"
#include "pge/rref/stage1_merge_extend.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool ok = true;

void chk(bool cond, const std::string& what) {
    if (!cond) {
        ok = false;
        std::cout << "  FAIL: " << what << "\n";
    }
}

// ---------------------------------------------------------------- helpers --
Bits mk(int width, const std::vector<int>& idx) {
    Bits b(width);
    for (int i : idx) b[i] = 1;
    return b;
}

Bits bit_and(const Bits& a, const Bits& b) {
    Bits r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = (a[i] && b[i]) ? 1 : 0;
    return r;
}

Bits bit_andnot(const Bits& a, const Bits& b) {   // a & ~b
    Bits r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = (a[i] && !b[i]) ? 1 : 0;
    return r;
}

Bits bit_or(const Bits& a, const Bits& b) {
    Bits r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = (a[i] || b[i]) ? 1 : 0;
    return r;
}

Bits bit_xor(const Bits& a, const Bits& b) {
    Bits r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = a[i] ^ b[i];
    return r;
}

// One fault's stimulus.
struct Fault {
    Bits M, c_idx, s_new, L_new;
};

// Expected outputs of one transaction.
struct Expect {
    std::vector<Bits> M_prime, L_new;    // [m]
    Bits det_mask_final, s_new, c_idx;
};

// --------------------------------------------------------------- reference --
// Independent replay of the spec: shadow M_T and det_mask, same formulas.
struct Ref {
    int banks, depth, width, m, n_clusters, n_logical;
    std::vector<Bits> T;          // [width][width]
    std::vector<Bits> det_mask;   // [C][width]

    Ref(int b, int d, int mm, int c, int l)
        : banks(b), depth(d), width(b * d), m(mm), n_clusters(c), n_logical(l),
          T(width, Bits(width)), det_mask(c, Bits(width)) {}

    Expect run(const std::vector<Fault>& faults) {
        Bits merge(width), new_acc(width), s_acc(width), c_acc(n_clusters);
        std::vector<Bits> newv(m, Bits(width)), rawv(m, Bits(width));

        Expect e;
        e.M_prime.assign(m, Bits(width));
        e.L_new.assign(m, Bits(n_logical));

        for (std::size_t i = 0; i < faults.size(); ++i) {
            const Fault& ft = faults[i];
            for (int c = 0; c < n_clusters; ++c)
                if (ft.c_idx[c]) merge = bit_or(merge, det_mask[c]);

            const Bits new_i = bit_andnot(ft.M, merge);
            const Bits old_i = bit_and(ft.M, merge);

            Bits raw(width);
            for (int k = 0; k < width; ++k)
                if (old_i[k]) raw = bit_xor(raw, T[k]);

            newv[i] = new_i;
            rawv[i] = raw;
            new_acc = bit_or(new_acc, new_i);
            s_acc   = bit_or(s_acc, ft.s_new);
            for (int c = 0; c < n_clusters; ++c) if (ft.c_idx[c]) c_acc[c] = 1;
            e.L_new[i] = ft.L_new;

            // extension: a new column becomes e_k
            for (int k = 0; k < width; ++k)
                if (new_i[k]) { T[k] = Bits(width); T[k][k] = 1; }
        }

        const Bits final_mask = bit_or(merge, new_acc);
        for (int i = 0; i < m; ++i)
            e.M_prime[i] = bit_and(bit_xor(rawv[i], newv[i]), final_mask);
        e.det_mask_final = final_mask;
        e.s_new = bit_and(s_acc, new_acc);   // only new rows take a raw syndrome bit
        e.c_idx = c_acc;

        for (int c = 0; c < n_clusters; ++c)
            if (c_acc[c]) det_mask[c] = final_mask;
        return e;
    }
};

// ----------------------------------------------------------------- harness --
struct Harness {
    int banks, depth, width, m, n_clusters, n_logical;
    int slot_bits() const { int k = 1; while ((1 << k) < n_clusters) ++k; return k; }   // the DUT default

    sc_clock clk;
    sc_signal<bool> rst, in_valid, in_last, out_valid;
    sc_signal<Bits> in_M, in_c_idx, in_s_new, in_L_new, in_named;
    sc_signal<uint32_t> in_slot;   // the surviving slot of the transaction
    sc_signal<Bits> out_det_mask_final, out_s_new, out_c_idx;
    sc_vector<sc_signal<Bits>> out_M_prime, out_L_new;

    sc_vector<sc_signal<bool>>     rd_en, wr_en;
    sc_vector<sc_signal<uint32_t>> rd_addr, wr_addr;
    sc_vector<sc_signal<Bits>>     rd_data, wr_data;

    emu::Stage1MergeExtend s1;
    emu::BankedRAM         ram;

    Harness(const std::string& p, int B, int D, int M, int C, int L)
        : banks(B), depth(D), width(B * D), m(M), n_clusters(C), n_logical(L),
          clk((p + "_clk").c_str(), sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          out_M_prime((p + "_mp").c_str(), M), out_L_new((p + "_ln").c_str(), M),
          rd_en((p + "_re").c_str(), B),   wr_en((p + "_we").c_str(), B),
          rd_addr((p + "_ra").c_str(), B), wr_addr((p + "_wa").c_str(), B),
          rd_data((p + "_rd").c_str(), B), wr_data((p + "_wd").c_str(), B),
          s1((p + "_s1").c_str(), B, D, M, C, L),
          ram((p + "_ram").c_str(), B, D, B * D) {
        s1.clk(clk); s1.rst(rst); ram.clk(clk);   // the store has no reset
        s1.in_valid(in_valid); s1.in_last(in_last);
        s1.in_M(in_M); s1.in_c_idx(in_c_idx); s1.in_slot(in_slot); s1.in_named(in_named);
        s1.in_s_new(in_s_new); s1.in_L_new(in_L_new);
        s1.out_valid(out_valid);
        s1.out_det_mask_final(out_det_mask_final);
        s1.out_s_new(out_s_new); s1.out_c_idx(out_c_idx);
        for (int i = 0; i < M; ++i) {
            s1.out_M_prime[i](out_M_prime[i]);
            s1.out_L_new[i](out_L_new[i]);
        }
        for (int b = 0; b < B; ++b) {
            s1.rd_en[b](rd_en[b]);   ram.rd_en[b](rd_en[b]);
            s1.rd_addr[b](rd_addr[b]); ram.rd_addr[b](rd_addr[b]);
            s1.rd_data[b](rd_data[b]); ram.rd_data[b](rd_data[b]);
            s1.wr_en[b](wr_en[b]);   ram.wr_en[b](wr_en[b]);
            s1.wr_addr[b](wr_addr[b]); ram.wr_addr[b](wr_addr[b]);
            s1.wr_data[b](wr_data[b]); ram.wr_data[b](wr_data[b]);
        }
        idle();
    }

    void idle() {
        in_valid.write(false); in_last.write(false);
        in_M.write(Bits(width)); in_c_idx.write(Bits(n_clusters));
        in_named.write(emu::named_from_onehot(Bits(n_clusters), n_clusters, slot_bits()));
        in_s_new.write(Bits(width)); in_L_new.write(Bits(n_logical));
    }

    void cycle() { sc_start(10, SC_NS); }

    void reset() {
        rst.write(true); cycle();
        rst.write(false); idle();
    }

    void drive(const Fault& f, bool last) {
        in_valid.write(true); in_last.write(last);
        in_M.write(f.M); in_c_idx.write(f.c_idx);
        in_named.write(emu::named_from_onehot(f.c_idx, n_clusters, slot_bits()));
        in_s_new.write(f.s_new); in_L_new.write(f.L_new);
    }

    // Run one transaction; returns the cycle count from first beat to out_valid.
    int run(const std::vector<Fault>& faults, int gap_after = -1) {
        int cycles = 0;
        // survivor = the lowest slot the transaction names, the same on every beat
        uint32_t survivor = 0;
        for (int c = n_clusters - 1; c >= 0; --c)
            for (const Fault& f : faults) if (f.c_idx[c]) survivor = uint32_t(c);
        in_slot.write(survivor);
        for (std::size_t i = 0; i < faults.size(); ++i) {
            drive(faults[i], i + 1 == faults.size());
            cycle(); ++cycles;
            idle();
            if (static_cast<int>(i) == gap_after) { cycle(); ++cycles; }
        }
        while (!out_valid.read()) {
            cycle(); ++cycles;
            if (cycles > 200) { chk(false, "transaction never completed"); break; }
        }
        return cycles;
    }

    void compare(const Expect& e, const std::string& tag) {
        for (int i = 0; i < m; ++i) {
            chk(out_M_prime[i].read() == e.M_prime[i],
                tag + ": M'[" + std::to_string(i) + "]");
            chk(out_L_new[i].read() == e.L_new[i],
                tag + ": L_new[" + std::to_string(i) + "]");
        }
        chk(out_det_mask_final.read() == e.det_mask_final, tag + ": det_mask_final");
        chk(out_s_new.read() == e.s_new, tag + ": s_new");
        chk(out_c_idx.read() == e.c_idx, tag + ": c_idx");
    }
};

// A fault's checks: one random offset in each of a random subset of banks.
Bits gen_fault(std::mt19937& rng, int banks, int depth, int max_deg,
               std::vector<int>* pool) {
    Bits M(banks * depth);
    const int deg = 1 + int(rng() % max_deg);
    std::vector<int> chosen;
    for (int b = 0; b < banks && int(chosen.size()) < deg; ++b)
        if (rng() % 2) chosen.push_back(b);
    if (chosen.empty()) chosen.push_back(int(rng() % banks));
    for (int b : chosen) {
        int idx;
        // reuse a known check sometimes, so old columns and merges occur
        if (pool && !pool->empty() && (rng() % 3) == 0) {
            idx = (*pool)[rng() % pool->size()];
            if (idx % banks != b) idx = int(rng() % depth) * banks + b;
        } else {
            idx = int(rng() % depth) * banks + b;
        }
        M[idx] = 1;
        if (pool) pool->push_back(idx);
    }
    return M;
}

}  // namespace

int sc_main(int, char*[]) {
    // both harnesses exist before the first sc_start
    const int B  = 4,  D  = 4,  W  = B * D,  M  = 4, C  = 6,  L  = 2;
    const int RB = 16, RD = 40, RW = RB * RD, RM = 4, RC = 70, RL = 1;

    Harness h("s", B, D, M, C, L);
    Harness hr("r", RB, RD, RM, RC, RL);
    Ref ref(B, D, M, C, L);
    Ref refr(RB, RD, RM, RC, RL);

    // ---------------- small geometry: directed cases ----------------
    {
        // --- 1. reset ---
        h.reset();
        chk(!h.out_valid.read(), "reset: out_valid low");
        for (int b = 0; b < B; ++b) {
            chk(!h.rd_en[b].read(), "reset: rd_en quiet");
            chk(!h.wr_en[b].read(), "reset: wr_en quiet");
        }

        // --- 2. n = 1, and out_valid exactly one cycle after the beat ---
        {
            std::vector<Fault> t = {{mk(W, {0, 5}), Bits(C), mk(W, {0}), mk(L, {0})}};
            Expect e = ref.run(t);
            int cycles = h.run(t);
            chk(cycles == 1, "n=1: out_valid the cycle after the fault");
            h.compare(e, "n=1");
            h.cycle();
        }

        // --- 3. n = m ---
        {
            std::vector<Fault> t = {
                {mk(W, {1, 6}),   Bits(C), mk(W, {1}),  mk(L, {1})},
                {mk(W, {2, 7}),   Bits(C), mk(W, {7}),  Bits(L)},
                {mk(W, {3, 8}),   Bits(C), Bits(W),     mk(L, {0})},
                {mk(W, {9, 14}),  Bits(C), mk(W, {14}), mk(L, {0, 1})},
            };
            Expect e = ref.run(t);
            int cycles = h.run(t);
            chk(cycles == M, "n=m: completes in m cycles");
            h.compare(e, "n=m");
            h.cycle();
        }

        // --- 4. short transaction AFTER a full one: unused slots must be zero ---
        {
            std::vector<Fault> t = {
                {mk(W, {4}), Bits(C), mk(W, {4}), mk(L, {1})},
                {mk(W, {5}), Bits(C), Bits(W),    Bits(L)},
            };
            Expect e = ref.run(t);
            h.run(t);
            h.compare(e, "short-after-full");
            for (int i = 2; i < M; ++i) {
                chk(h.out_M_prime[i].read() == Bits(W),
                    "short: unused M'[" + std::to_string(i) + "] is zero");
                chk(h.out_L_new[i].read() == Bits(L),
                    "short: unused L_new[" + std::to_string(i) + "] is zero");
            }
            h.cycle();
        }

        // --- 5. the same NEW check touched by two beats ---
        {
            const int k = 11;                       // fresh: never used above
            std::vector<Fault> t = {
                {mk(W, {k}),     Bits(C), Bits(W), Bits(L)},
                {mk(W, {k, 12}), Bits(C), Bits(W), Bits(L)},
            };
            Expect e = ref.run(t);
            h.run(t);
            h.compare(e, "repeated-new-check");
            // both beats must carry e_k, not one of them
            chk(h.out_M_prime[0].read()[k] == 1, "repeated: fault 0 has e_k");
            chk(h.out_M_prime[1].read()[k] == 1, "repeated: fault 1 has e_k");
            h.cycle();
        }

        // --- 6. non-trivial merge: select clusters populated above ---
        {
            std::vector<Fault> t = {
                {mk(W, {0, 5}), mk(C, {0}), Bits(W), Bits(L)},
                {mk(W, {1, 6}), mk(C, {1}), Bits(W), Bits(L)},
            };
            Expect e = ref.run(t);
            h.run(t);
            h.compare(e, "merge");
            chk(e.det_mask_final.any(), "merge: det_mask_final is non-empty");
            h.cycle();
        }

        // --- 7. in_valid gap mid-stream ---
        {
            std::vector<Fault> t = {
                {mk(W, {2, 13}), Bits(C), mk(W, {2}), Bits(L)},
                {mk(W, {3, 10}), Bits(C), Bits(W),    mk(L, {1})},
                {mk(W, {8, 15}), Bits(C), Bits(W),    Bits(L)},
            };
            Expect e = ref.run(t);
            int cycles = h.run(t, /*gap_after=*/0);
            chk(cycles == 4, "gap: one stall cycle extends the transaction by one");
            h.compare(e, "gap");
            h.cycle();
        }

        // --- 8. an old check on the last fault of a full transaction (folded on
        //        the completing edge); check 1 sits in cluster 0 from case 6 ---
        {
            std::vector<Fault> pre = {{mk(W, {7}), mk(C, {4}), Bits(W), Bits(L)}};
            Expect ep = ref.run(pre);
            h.run(pre);
            h.compare(ep, "old-on-last: setup");
            h.cycle();

            std::vector<Fault> t = {
                {mk(W, {1}),    mk(C, {0}), Bits(W), Bits(L)},
                {mk(W, {2}),    Bits(C),    Bits(W), Bits(L)},
                {mk(W, {3}),    Bits(C),    Bits(W), Bits(L)},
                {mk(W, {7, 9}), mk(C, {4}), Bits(W), Bits(L)},   // 7 is OLD
            };
            Expect e = ref.run(t);
            h.run(t);
            h.compare(e, "old-on-last");
            chk(h.out_M_prime[3].read()[7] == 1,
                "old-on-last: the last fault's old column was read");
            h.cycle();
        }

        // not tested: more than m faults without in_last (Stage1 throws inside
        // an SC_METHOD, which SystemC turns into an abort)
    }

    // ---------------- real geometry: randomised ----------------
    {
        hr.reset();

        std::mt19937 rng(20260816);
        std::vector<int> pool;
        // live[c] = the slot cluster c now lives in; only live slots are named
        std::vector<int> live(RC);
        for (int c = 0; c < RC; ++c) live[c] = c;

        // periodic reset, so checks become new again (several fresh ramps)
        for (int t = 0; t < 60; ++t) {
            if (t % 10 == 0) {
                hr.reset();
                refr = Ref(RB, RD, RM, RC, RL);
                pool.clear();
                for (int c = 0; c < RC; ++c) live[c] = c;
            }
            const int n = 1 + int(rng() % RM);
            std::vector<Fault> faults;
            for (int i = 0; i < n; ++i) {
                Fault f;
                f.M     = gen_fault(rng, RB, RD, 6, &pool);
                f.c_idx = Bits(RC);
                // a couple of random clusters ...
                for (int r = 0; r < 2; ++r)
                    if (rng() % 2) f.c_idx[live[rng() % RC]] = 1;
                // ... plus every cluster holding one of the fault's checks (closure rule)
                for (int c = 0; c < RC; ++c)
                    if (bit_and(refr.det_mask[c], f.M).any()) f.c_idx[live[c]] = 1;
                f.s_new = Bits(RW);
                for (int r = 0; r < 3; ++r) f.s_new[rng() % RW] = 1;
                f.L_new = Bits(RL);
                if (rng() % 2) f.L_new[0] = 1;
                faults.push_back(f);
            }
            Expect e = refr.run(faults);
            int cycles = hr.run(faults);
            // every named cluster now lives in the survivor (the lowest named slot)
            {
                int survivor = -1;
                for (int c = RC - 1; c >= 0; --c)
                    for (const Fault& f : faults) if (f.c_idx[c]) survivor = c;
                if (survivor >= 0)
                    for (int c = 0; c < RC; ++c)
                        for (const Fault& f : faults)
                            if (f.c_idx[live[c]]) { live[c] = survivor; break; }
            }
            chk(cycles == n,
                "random t" + std::to_string(t) + ": completes in n cycles");
            hr.compare(e, "random t" + std::to_string(t));
            hr.cycle();
        }
    }

    std::cout << (ok ? "test_stage1_merge_extend: PASS\n"
                     : "test_stage1_merge_extend: FAIL\n");
    return ok ? 0 : 1;
}
