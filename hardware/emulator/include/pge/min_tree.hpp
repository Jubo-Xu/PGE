// min_tree.hpp - the scan's candidate reduction: B candidates in, one out.
//
// Picks the smallest (vw, fault id) pair, vw first and fault id on a tie (the
// golden model's key); an invalid input never wins, with none valid the
// outputs are zero.  log2(banks) levels of two-input compares with `stages`
// registers spread between them (latency = stages; 0 = combinational).
// in_last rides through the same registers and comes out as out_last with
// the result of its cycle; the control watches out_last, not latency().
// rst clears the valid bits and the marker.
//
// Parameters:
//   banks        candidate inputs (power of two)
//   stages       pipeline registers inserted between levels, 0..levels
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "signals.hpp"

namespace emu {

SC_MODULE(MinTree) {
    sc_core::sc_in<bool> clk;     // used only when stages > 0; always bound
    sc_core::sc_in<bool> rst;     // synchronous, active high; same

    sc_core::sc_in<Bits>                            cand_valid;   // [banks]
    sc_core::sc_vector<sc_core::sc_in<uint32_t>>    cand_vw;      // [banks]
    sc_core::sc_vector<sc_core::sc_in<uint32_t>>    cand_fault;   // [banks]
    sc_core::sc_in<bool>                            in_last;

    sc_core::sc_out<bool>     min_valid;
    sc_core::sc_out<uint32_t> min_vw;
    sc_core::sc_out<uint32_t> min_fault;
    sc_core::sc_out<bool>     out_last;

    MinTree(sc_core::sc_module_name nm, int banks, int stages);

    int banks()   const { return banks_; }
    int levels()  const { return levels_; }
    int latency() const { return stages_; }

  private:
    struct Cand { bool valid = false; uint32_t vw = 0, fault = 0; };
    struct Stage { std::vector<Cand> c; bool last = false; };

    static Cand pick(const Cand& a, const Cand& b);
    static std::vector<Cand> reduce(std::vector<Cand> c, int n_levels);

    std::vector<Cand> read_inputs() const;
    void drive(const Cand& r, bool last);

    void comb();   // stages == 0: inputs -> outputs
    void tick();   // stages  > 0: shift the stage registers, drive outputs

    int banks_, levels_, stages_;
    // seg_levels_[s] = levels between register s-1 and register s; segment 0
    // is fed by the inputs and segment stages_ drives the outputs.
    std::vector<int> seg_levels_;
    // Stage registers, owned by tick() alone.
    std::vector<Stage> stage_;
};

}  // namespace emu
