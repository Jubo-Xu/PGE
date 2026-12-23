// fault_words.hpp - the three per-fault memories, read on fetch and held.
//
// On fetch_valid reads the fault's fault_to_checks, fault_positions and
// fault_info words from three block RAMs sharing the address and holds them
// until the next fetch.  A request in cycle T gives word_valid and the words
// from T+1 on (T+1 the ROMs' live output, later the holding register).  The
// words pass through as the compiler packed them (serializer.py).  rst clears
// word_valid only.
//
// Parameters:
//   n_fault         words per memory
//   checks_bits     width of a fault_to_checks word
//   positions_bits  width of a fault_positions word
//   info_bits       width of a fault_info word
#pragma once

#include <systemc>

#include <cstdint>
#include <string>
#include <vector>

#include "lib/sync_rom.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(FaultWords) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    sc_core::sc_in<bool>     fetch_valid;
    sc_core::sc_in<uint32_t> fetch_fault;

    sc_core::sc_out<bool>     word_valid;
    sc_core::sc_out<uint32_t> word_fault;
    sc_core::sc_out<Bits>     word_checks;      // [checks_bits]
    sc_core::sc_out<Bits>     word_positions;   // [positions_bits]
    sc_core::sc_out<Bits>     word_info;        // [info_bits]

    FaultWords(sc_core::sc_module_name nm, int n_fault, int checks_bits,
               int positions_bits, int info_bits);

    // config-time init
    void load(const std::vector<Bits>& checks, const std::vector<Bits>& positions,
              const std::vector<Bits>& info);
    void load_mem_files(const std::string& checks_path,
                        const std::string& positions_path,
                        const std::string& info_path, const std::string& fmt);

  private:
    void present();   // combinational: live ROM data or the holding register
    void tick();      // clocked: capture the live data, track the fault id

    int checks_bits_, positions_bits_, info_bits_;

    SyncROM checks_rom_, positions_rom_, info_rom_;

    // ROM wiring
    sc_core::sc_signal<Bits> rom_checks_, rom_positions_, rom_info_;
    sc_core::sc_signal<bool> rom_valid_, rom_valid_p_, rom_valid_i_;

    // holding register
    sc_core::sc_signal<bool>     held_valid_;
    sc_core::sc_signal<uint32_t> held_fault_, pending_fault_;
    sc_core::sc_signal<Bits>     held_checks_, held_positions_, held_info_;
};

}  // namespace emu
