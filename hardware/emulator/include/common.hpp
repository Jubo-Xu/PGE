// common.hpp - project-wide vocabulary and constants.
//
// The emu namespace, generic hardware type aliases and global simulation
// constants; block data structures live next to the block that owns them.
#pragma once

#include <systemc>

#include <cstdint>

namespace emu {

// --- generic hardware value types (not tied to any block) -------------------
using Bit = bool;  // a single 1-bit wire value

// --- generic hardware helpers -----------------------------------------------
// Bits needed to index num_items entries: ceil(log2 num_items), min 1.
inline int index_width(int num_items) {
    int iw = 1;
    while ((1u << iw) < static_cast<unsigned>(num_items)) ++iw;
    return iw;
}

// --- global simulation constants --------------------------------------------
// One cycle = one tick of the system clock; only cycle counts matter.
constexpr double     kDefaultClockPeriodNs = 10.0;
constexpr sc_core::sc_time_unit kTimeUnit  = sc_core::SC_NS;

}  // namespace emu
