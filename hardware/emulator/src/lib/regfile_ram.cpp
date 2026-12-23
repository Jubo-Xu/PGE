#include "lib/regfile_ram.hpp"

#include <stdexcept>

#include "lib/memfile.hpp"
#include "log.hpp"

namespace emu {

RegFileRAM::RegFileRAM(sc_core::sc_module_name nm, int depth, int width,
                       int read_ports)
    : width_(width), read_ports_(read_ports), mem_(depth, Bits(width)) {
    if (read_ports != 1 && read_ports != 2)
        throw std::invalid_argument("RegFileRAM: read_ports must be 1 or 2");
    SC_HAS_PROCESS(RegFileRAM);
    SC_METHOD(read_a);
    sensitive << wr_addr << written_;
    if (read_ports_ == 2) {
        SC_METHOD(read_b);
        sensitive << rd_addr_b << written_;
    }
    SC_METHOD(write);
    sensitive << clk.pos();
}

Bits RegFileRAM::word_at(uint32_t a) const {
    return a < mem_.size() ? mem_[a] : Bits(width_);
}

void RegFileRAM::read_a() { rd_data_a.write(word_at(wr_addr.read())); }
void RegFileRAM::read_b() { rd_data_b.write(word_at(rd_addr_b.read())); }

void RegFileRAM::write() {
    if (!wr_en.read()) return;
    const uint32_t a = wr_addr.read();
    if (a >= mem_.size()) {
        log_error(name(), "write address out of range");
        return;
    }
    mem_[a] = wr_data.read();
    written_.write(!written_.read());
}

void RegFileRAM::load(const std::vector<Bits>& words) {
    for (const auto& w : words)
        sc_assert(w.size() == static_cast<std::size_t>(width_));
    mem_ = words;
    written_.write(!written_.read());
}

void RegFileRAM::load_mem_file(const std::string& path, const std::string& fmt) {
    std::vector<Bits> words = load_mem(path, width_, fmt);
    if (words.empty()) { log_error(name(), "cannot open mem file: " + path); return; }
    mem_ = std::move(words);
    written_.write(!written_.read());
}

}  // namespace emu
