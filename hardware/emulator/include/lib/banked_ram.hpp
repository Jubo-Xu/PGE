// banked_ram.hpp - banked read/write RAM (the RREF's M_T column store).
//
// banks * depth words of width bits; index -> bank = index & (banks - 1),
// offset = index >> log2(banks) (banks a power of two, the compiler's
// relabelling).  One read and one write port per bank.  Asynchronous read
// (distributed RAM): rd_data follows rd_addr within the cycle, a bank with
// rd_en low drives zero, a read during a write to the same word returns the
// old word.  No reset (a RAM with one would not map to RAM in synthesis): a
// column is only read after the transaction that wrote it.
//
// Parameters:
//   banks  number of banks (power of two)
//   depth  words per bank
//   width  bits per word
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "signals.hpp"

namespace emu {

SC_MODULE(BankedRAM) {
    sc_core::sc_in<bool> clk;

    sc_core::sc_vector<sc_core::sc_in<bool>>     rd_en;    // [banks]
    sc_core::sc_vector<sc_core::sc_in<uint32_t>> rd_addr;  // [banks] offsets
    sc_core::sc_vector<sc_core::sc_out<Bits>>    rd_data;  // [banks] asynchronous

    sc_core::sc_vector<sc_core::sc_in<bool>>     wr_en;    // [banks]
    sc_core::sc_vector<sc_core::sc_in<uint32_t>> wr_addr;  // [banks] offsets
    sc_core::sc_vector<sc_core::sc_in<Bits>>     wr_data;  // [banks]

    BankedRAM(sc_core::sc_module_name nm, int banks, int depth, int width);

    // Address decode, exposed so callers never open-code the bit-slice.
    int bank_of(int index)   const { return index & (banks_ - 1); }
    int offset_of(int index) const { return index >> bank_shift_; }

    int banks() const { return banks_; }
    int depth() const { return depth_; }
    int width() const { return width_; }

    // Tests and debug only: no port, no process, no simulation time.
    const Bits& debug_word(int bank, int offset) const { return mem_[bank][offset]; }
    // Overwrite one word (e.g. fill the store with junk before a shot).
    void debug_poke(int bank, int offset, const Bits& word);

  private:
    void read();    // combinational: rd_data from rd_en / rd_addr / the array
    void write();   // clocked: the writes land

    int banks_, depth_, width_, bank_shift_;
    std::vector<std::vector<Bits>> mem_;   // [bank][offset]
    sc_core::sc_signal<bool> written_;     // toggles on every write so read() re-runs
};

}  // namespace emu
