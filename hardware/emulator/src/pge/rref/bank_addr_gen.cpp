#include "pge/rref/bank_addr_gen.hpp"

#include <stdexcept>

namespace emu {

BankAddrGen::BankAddrGen(int banks, int depth)
    : banks_(banks), depth_(depth), width_(banks * depth) {
    if (banks < 1 || (banks & (banks - 1)) != 0)
        throw std::invalid_argument("BankAddrGen: banks must be a power of two");
    if (depth < 1)
        throw std::invalid_argument("BankAddrGen: depth must be >= 1");
}

BankAddrs BankAddrGen::eval(const Bits& mask) const {
    if (static_cast<int>(mask.size()) != width_)
        throw std::invalid_argument(
            "BankAddrGen: mask width does not match banks*depth");

    BankAddrs out;
    out.en = Bits(banks_);
    out.addr.assign(banks_, 0);
    out.next_mask = Bits(width_);

    for (int b = 0; b < banks_; ++b) {
        // Bank b's row is mask[j*banks + b] for j = 0..depth-1 (wiring in hardware).
        int low = -1;
        for (int j = 0; j < depth_; ++j) {
            if (mask[j * banks_ + b]) { low = j; break; }
        }

        // No set bit: en 0, addr 0, and nothing carried into next_mask.
        if (low < 0) continue;

        out.en[b]   = 1;
        out.addr[b] = low;

        // next_mask keeps everything above the emitted bit.
        for (int j = low + 1; j < depth_; ++j)
            out.next_mask[j * banks_ + b] = mask[j * banks_ + b];
    }

    return out;
}

}  // namespace emu
