// sync_rom.hpp - synchronous-read ROM (block RAM), the registered sibling of RegFileROM.
//
// Assert en with addr; one cycle later data = mem[addr] and data_valid is
// high; back-to-back reads stream without a bubble.  No reset (a BRAM output
// register has none): data_valid follows en by one cycle on its own.  data is
// zeroed while data_valid is low.
//
// Parameters:
//   depth  number of words
//   width  bits per word
#pragma once

#include <systemc>

#include <cstdint>
#include <string>
#include <vector>

#include "signals.hpp"

namespace emu {

SC_MODULE(SyncROM) {
    sc_core::sc_in<bool>     clk;
    sc_core::sc_in<bool>     en;    // read enable
    sc_core::sc_in<uint32_t> addr;  // read address (sampled when en)

    sc_core::sc_out<Bits> data;        // mem[addr] one cycle after en (0 when !data_valid)
    sc_core::sc_out<bool> data_valid;  // en, delayed one cycle

    SyncROM(sc_core::sc_module_name nm, int depth, int width);

    // config-time init (same interface as RegFileROM)
    void load(const std::vector<Bits>& words);
    void load_mem_file(const std::string& path, const std::string& fmt);  // fmt = "hex" | "bin"

    std::size_t depth() const { return mem_.size(); }
    int         width() const { return width_; }

  private:
    void tick();  // clocked read (no reset)

    int               width_;
    std::vector<Bits> mem_;
};

}  // namespace emu
