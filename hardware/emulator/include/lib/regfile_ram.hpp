// regfile_ram.hpp - read/write regfile with asynchronous reads (distributed RAM).
//
// The writable sibling of RegFileROM.  Port A: wr_addr / wr_en / wr_data plus
// rd_data_a, an asynchronous read at wr_addr (the read-modify-write path).
// Port B (read_ports == 2): an independent asynchronous read.  Every read
// returns the word before the edge; the write lands at the edge.  No reset:
// contents come from load() / load_mem_file() or the owner's init walk.
//
// Parameters:
//   depth        number of words
//   width        bits per word
//   read_ports   1 = port A only, 2 = port A + port B
#pragma once

#include <systemc>

#include <cstdint>
#include <string>
#include <vector>

#include "signals.hpp"

namespace emu {

SC_MODULE(RegFileRAM) {
    sc_core::sc_in<bool> clk;

    // port A: write side, with asynchronous read-back at wr_addr
    sc_core::sc_in<bool>     wr_en;
    sc_core::sc_in<uint32_t> wr_addr;
    sc_core::sc_in<Bits>     wr_data;
    sc_core::sc_out<Bits>    rd_data_a;

    // port B: independent asynchronous read (bound only when read_ports == 2)
    sc_core::sc_in<uint32_t> rd_addr_b;
    sc_core::sc_out<Bits>    rd_data_b;

    RegFileRAM(sc_core::sc_module_name nm, int depth, int width, int read_ports);

    // config-time init
    void load(const std::vector<Bits>& words);
    void load_mem_file(const std::string& path, const std::string& fmt);

    std::size_t depth()      const { return mem_.size(); }
    int         width()      const { return width_; }
    int         read_ports() const { return read_ports_; }

    // tests and debug only: the stored word, no port involved
    Bits peek(uint32_t a) const { return word_at(a); }

  private:
    void read_a();   // combinational: rd_data_a = mem[wr_addr]
    void read_b();   // combinational: rd_data_b = mem[rd_addr_b]
    void write();    // clocked: mem[wr_addr] <= wr_data when wr_en

    Bits word_at(uint32_t a) const;

    int width_, read_ports_;
    std::vector<Bits> mem_;
    // Reads are sensitive to this as well as to their address.
    sc_core::sc_signal<bool> written_;
};

}  // namespace emu
