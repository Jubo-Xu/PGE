// named_slots.hpp - the short list of cluster slots one fault names.
//
// A fault names at most checks_per_fault partner clusters plus the grown
// cluster; comparing a slot number against this list replaces a C-to-1 select
// into the one-hot c_idx, which it travels beside.  Packed like a fault word:
// entry i at bits [i * (1 + slot_bits) +: 1 + slot_bits], valid at bit 0, the
// slot number above; entries may repeat a slot.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "signals.hpp"

namespace emu {

inline int named_bits(int entries, int slot_bits) { return entries * (1 + slot_bits); }

inline void named_set(Bits& list, int entry, int slot_bits, uint32_t slot) {
    const std::size_t base = std::size_t(entry) * (1 + slot_bits);
    list[base] = 1;
    for (int k = 0; k < slot_bits; ++k) list[base + 1 + k] = (slot >> k) & 1u;
}

inline bool named_valid(const Bits& list, int entry, int slot_bits) {
    const std::size_t base = std::size_t(entry) * (1 + slot_bits);
    return base < list.size() && list[base];
}

inline uint32_t named_slot(const Bits& list, int entry, int slot_bits) {
    return extract(list, std::size_t(entry) * (1 + slot_bits) + 1, slot_bits);
}

// is `slot` one of the named slots
inline bool named_has(const Bits& list, int entries, int slot_bits, uint32_t slot) {
    for (int i = 0; i < entries; ++i)
        if (named_valid(list, i, slot_bits) && named_slot(list, i, slot_bits) == slot) return true;
    return false;
}

// the one-hot vector the list stands for
inline Bits named_to_onehot(const Bits& list, int entries, int slot_bits, int clusters) {
    Bits v(clusters);
    for (int i = 0; i < entries; ++i)
        if (named_valid(list, i, slot_bits)) {
            const uint32_t s = named_slot(list, i, slot_bits);
            if (s < uint32_t(clusters)) v[s] = 1;
        }
    return v;
}

// tests: the list for a one-hot vector (throws if it names more than `entries` slots)
inline Bits named_from_onehot(const Bits& onehot, int entries, int slot_bits) {
    Bits list(named_bits(entries, slot_bits));
    int n = 0;
    for (std::size_t c = 0; c < onehot.size(); ++c)
        if (onehot[c]) {
            if (n >= entries) throw std::runtime_error("named_from_onehot: too many slots");
            named_set(list, n++, slot_bits, uint32_t(c));
        }
    return list;
}

}  // namespace emu
