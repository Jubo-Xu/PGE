// banked_ram.cpp - see banked_ram.hpp.
#include "lib/banked_ram.hpp"

#include <stdexcept>

namespace emu {

BankedRAM::BankedRAM(sc_core::sc_module_name nm, int banks, int depth, int width)
    : sc_core::sc_module(nm),
      rd_en("rd_en", banks), rd_addr("rd_addr", banks), rd_data("rd_data", banks),
      wr_en("wr_en", banks), wr_addr("wr_addr", banks), wr_data("wr_data", banks),
      banks_(banks), depth_(depth), width_(width), bank_shift_(0) {
    if (banks_ < 1 || (banks_ & (banks_ - 1)))
        throw std::invalid_argument("BankedRAM: banks must be a power of two");
    if (depth_ < 1 || width_ < 1)
        throw std::invalid_argument("BankedRAM: depth and width must be >= 1");
    while ((1 << bank_shift_) < banks_) ++bank_shift_;
    mem_.assign(banks_, std::vector<Bits>(depth_, Bits(width_)));

    SC_HAS_PROCESS(BankedRAM);
    SC_METHOD(read);
    for (int b = 0; b < banks_; ++b) sensitive << rd_en[b] << rd_addr[b];
    sensitive << written_;

    SC_METHOD(write);
    sensitive << clk.pos();
    dont_initialize();
}

void BankedRAM::read() {
    for (int b = 0; b < banks_; ++b) {
        Bits out(width_);
        if (rd_en[b].read()) {
            const uint32_t a = rd_addr[b].read();
            if (a < static_cast<uint32_t>(depth_)) out = mem_[b][a];
        }
        rd_data[b].write(out);
    }
}

void BankedRAM::write() {
    bool any = false;
    for (int b = 0; b < banks_; ++b) {
        if (!wr_en[b].read()) continue;
        const uint32_t a = wr_addr[b].read();
        if (a < static_cast<uint32_t>(depth_)) { mem_[b][a] = wr_data[b].read(); any = true; }
    }
    if (any) written_.write(!written_.read());
}

void BankedRAM::debug_poke(int bank, int offset, const Bits& word) {
    mem_[bank][offset] = word;
    written_.write(!written_.read());
}

}  // namespace emu
