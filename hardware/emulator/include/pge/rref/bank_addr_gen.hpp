// bank_addr_gen.hpp - turn a pi-space detector bitmask into per-bank addresses.
//
// Purely combinational.  The compiler relabels detectors as pi(c) = offset *
// BANKS + bank, so bank b's bits are mask[j * BANKS + b], j = 0..DEPTH-1 (pure
// wiring).  Per bank: en = some bit set, addr = offset of the lowest set bit,
// next_mask = the mask with those bits cleared.  Stage 1 feeds one fault's
// checks (at most one per bank: one evaluation, next_mask zero); stage 3 feeds
// det_mask_final and iterates on next_mask (max popcount per bank cycles).
// An empty mask gives en, addr and next_mask all zero.
//
// Parameters:
//   banks  number of banks (power of two)
//   depth  words per bank; width = banks * depth (the pi index space)
#pragma once

#include <cstdint>
#include <vector>

#include "signals.hpp"

namespace emu {

// Result of one evaluation.
struct BankAddrs {
    Bits              en;         // [banks]  bank b has at least one set bit
    std::vector<int>  addr;       // [banks]  offset of the lowest set bit (0 if !en)
    Bits              next_mask;  // [width]  mask with the emitted bits cleared
};

class BankAddrGen {
  public:
    BankAddrGen(int banks, int depth);

    // mask is [width] in pi space.
    BankAddrs eval(const Bits& mask) const;

    int banks() const { return banks_; }
    int depth() const { return depth_; }
    int width() const { return width_; }

  private:
    int banks_, depth_, width_;
};

}  // namespace emu
