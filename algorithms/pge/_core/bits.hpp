// bits.hpp - word-level helpers shared by the RREF and the frontier.  Masks
// are arrays of 64-bit words, bit i of the mask = bit (i & 63) of word (i >> 6).
#pragma once

#include <cstdint>

namespace pge::bits {

inline bool get(const uint64_t* v, int32_t i) { return (v[i >> 6] >> (i & 63)) & 1; }
inline void set(uint64_t* v, int32_t i) { v[i >> 6] |= uint64_t(1) << (i & 63); }
inline void clear(uint64_t* v, int32_t i) { v[i >> 6] &= ~(uint64_t(1) << (i & 63)); }
inline int ctz(uint64_t w) { return __builtin_ctzll(w); }
inline int popcount(uint64_t w) { return __builtin_popcountll(w); }

}  // namespace pge::bits
