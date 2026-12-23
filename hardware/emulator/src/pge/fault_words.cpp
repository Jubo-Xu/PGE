#include "pge/fault_words.hpp"

#include <stdexcept>

namespace emu {

FaultWords::FaultWords(sc_core::sc_module_name nm, int n_fault, int checks_bits,
                       int positions_bits, int info_bits)
    : sc_core::sc_module(nm),
      checks_bits_(checks_bits), positions_bits_(positions_bits),
      info_bits_(info_bits),
      checks_rom_("checks_rom", n_fault, checks_bits),
      positions_rom_("positions_rom", n_fault, positions_bits),
      info_rom_("info_rom", n_fault, info_bits) {
    // three ROMs, one address and enable
    checks_rom_.clk(clk);
    checks_rom_.en(fetch_valid);
    checks_rom_.addr(fetch_fault);
    checks_rom_.data(rom_checks_);
    checks_rom_.data_valid(rom_valid_);

    positions_rom_.clk(clk);
    positions_rom_.en(fetch_valid);
    positions_rom_.addr(fetch_fault);
    positions_rom_.data(rom_positions_);
    positions_rom_.data_valid(rom_valid_p_);

    info_rom_.clk(clk);
    info_rom_.en(fetch_valid);
    info_rom_.addr(fetch_fault);
    info_rom_.data(rom_info_);
    info_rom_.data_valid(rom_valid_i_);

    SC_METHOD(present);
    sensitive << rom_valid_ << rom_checks_ << rom_positions_ << rom_info_
              << held_valid_ << held_fault_ << pending_fault_
              << held_checks_ << held_positions_ << held_info_;

    SC_METHOD(tick);
    sensitive << clk.pos();     // clock only; rst read as data inside
}

void FaultWords::present() {
    if (rom_valid_.read()) {
        // the cycle after a request: the ROMs' live output
        word_valid.write(true);
        word_fault.write(pending_fault_.read());
        word_checks.write(rom_checks_.read());
        word_positions.write(rom_positions_.read());
        word_info.write(rom_info_.read());
    } else {
        word_valid.write(held_valid_.read());
        word_fault.write(held_valid_.read() ? held_fault_.read() : 0);
        word_checks.write(held_valid_.read() ? held_checks_.read() : Bits(checks_bits_));
        word_positions.write(held_valid_.read() ? held_positions_.read() : Bits(positions_bits_));
        word_info.write(held_valid_.read() ? held_info_.read() : Bits(info_bits_));
    }
}

void FaultWords::tick() {
    if (rst.read()) {
        held_valid_.write(false);
        held_fault_.write(0);
        pending_fault_.write(0);
        held_checks_.write(Bits(checks_bits_));
        held_positions_.write(Bits(positions_bits_));
        held_info_.write(Bits(info_bits_));
        return;
    }
    // remember which fault the ROMs will answer for next cycle
    if (fetch_valid.read()) pending_fault_.write(fetch_fault.read());

    // capture the live output into the holding register
    if (rom_valid_.read()) {
        held_valid_.write(true);
        held_fault_.write(pending_fault_.read());
        held_checks_.write(rom_checks_.read());
        held_positions_.write(rom_positions_.read());
        held_info_.write(rom_info_.read());
    }
}

void FaultWords::load(const std::vector<Bits>& checks,
                      const std::vector<Bits>& positions,
                      const std::vector<Bits>& info) {
    if (checks.size() != positions.size() || checks.size() != info.size())
        throw std::invalid_argument("FaultWords: table lengths differ");
    checks_rom_.load(checks);
    positions_rom_.load(positions);
    info_rom_.load(info);
}

void FaultWords::load_mem_files(const std::string& checks_path,
                                const std::string& positions_path,
                                const std::string& info_path,
                                const std::string& fmt) {
    checks_rom_.load_mem_file(checks_path, fmt);
    positions_rom_.load_mem_file(positions_path, fmt);
    info_rom_.load_mem_file(info_path, fmt);
}

}  // namespace emu
