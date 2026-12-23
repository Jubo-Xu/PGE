#include "pge/min_tree.hpp"

#include <stdexcept>

namespace emu {

MinTree::MinTree(sc_core::sc_module_name nm, int banks, int stages)
    : sc_core::sc_module(nm),
      cand_vw("cand_vw", banks), cand_fault("cand_fault", banks),
      banks_(banks), stages_(stages) {
    if (banks < 1 || (banks & (banks - 1)) != 0)
        throw std::invalid_argument("MinTree: banks must be a power of two");
    levels_ = 0;
    while ((1 << levels_) < banks) ++levels_;
    if (stages < 0 || stages > levels_)
        throw std::invalid_argument("MinTree: stages must be in 0..levels");

    // Levels spread over `stages` segments, each followed by a register, the
    // last register being the output (latency = stages); earlier segments take
    // the extra level.  stages == 0: one segment, no register.
    const int segments = stages_ > 0 ? stages_ : 1;
    seg_levels_.assign(segments, 0);
    for (int l = 0; l < levels_; ++l) seg_levels_[l % segments] += 1;

    stage_.assign(stages_, Stage{});

    if (stages_ == 0) {
        SC_METHOD(comb);
        sensitive << cand_valid << in_last;
        for (int b = 0; b < banks_; ++b) sensitive << cand_vw[b] << cand_fault[b];
    } else {
        SC_METHOD(tick);
        sensitive << clk.pos();        // clock only: rst is read as data inside
    }
}

MinTree::Cand MinTree::pick(const Cand& a, const Cand& b) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    // Lexicographic (vw, fault): smaller vw wins, a tie goes to the smaller id.
    if (b.vw < a.vw || (b.vw == a.vw && b.fault < a.fault)) return b;
    return a;
}

std::vector<MinTree::Cand> MinTree::reduce(std::vector<Cand> c, int n_levels) {
    for (int l = 0; l < n_levels; ++l) {
        std::vector<Cand> next(c.size() / 2);
        for (std::size_t i = 0; i < next.size(); ++i)
            next[i] = pick(c[2 * i], c[2 * i + 1]);
        c.swap(next);
    }
    return c;
}

std::vector<MinTree::Cand> MinTree::read_inputs() const {
    // A not-yet-driven signal is an empty vector: treat it as all-invalid.
    const Bits& v = cand_valid.read();
    std::vector<Cand> c(banks_);
    for (int b = 0; b < banks_; ++b) {
        const bool valid = b < int(v.size()) && v[b] != 0;
        c[b] = {valid, cand_vw[b].read(), cand_fault[b].read()};
    }
    return c;
}

void MinTree::drive(const Cand& r, bool last) {
    min_valid.write(r.valid);
    min_vw.write(r.valid ? r.vw : 0);
    min_fault.write(r.valid ? r.fault : 0);
    out_last.write(last);
}

void MinTree::comb() {
    drive(reduce(read_inputs(), levels_)[0], in_last.read());
}

void MinTree::tick() {
    if (rst.read()) {
        for (Stage& s : stage_) s = Stage{};
        drive(Cand{}, false);
        return;
    }
    // Every stage takes its segment applied to the previous value of the stage
    // before it (the inputs for stage 0); an empty vector = cleared by reset.
    std::vector<Stage> next(stages_);
    for (int s = 0; s < stages_; ++s) {
        if (s == 0) {
            next[0].c    = reduce(read_inputs(), seg_levels_[0]);
            next[0].last = in_last.read();
        } else if (!stage_[s - 1].c.empty()) {
            next[s].c    = reduce(stage_[s - 1].c, seg_levels_[s]);
            next[s].last = stage_[s - 1].last;
        }
    }
    // The last register is the output.
    const Stage& out = next[stages_ - 1];
    if (out.c.empty()) drive(Cand{}, false);
    else               drive(out.c[0], out.last);

    stage_.swap(next);
}

}  // namespace emu
