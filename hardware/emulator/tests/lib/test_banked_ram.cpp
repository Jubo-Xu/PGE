// test_banked_ram.cpp - unit test for BankedRAM.
//
// Drives the ports at the M_T geometry (16 banks x 40 deep x 640-bit words) and
// checks: bit-slice decode, asynchronous read, read-during-write (old word in
// the write cycle), all banks read in one cycle, a disabled bank drives zero,
// out-of-range reads zero, no reset (poked junk stays).
#include <systemc>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "lib/banked_ram.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

Bits mk(int width, int seed) {
    Bits b(width);
    for (int i = 0; i < width; ++i) b[i] = (seed >> (i % 31)) & 1;
    if (seed) b[seed % width] = 1;
    return b;
}

bool ok = true;
void chk(bool cond, const std::string& what) {
    if (!cond) { ok = false; std::cout << "  FAIL: " << what << "\n"; }
}

struct Harness {
    int banks, depth, width;
    sc_clock clk;
    sc_vector<sc_signal<bool>>     rd_en, wr_en;
    sc_vector<sc_signal<uint32_t>> rd_addr, wr_addr;
    sc_vector<sc_signal<Bits>>     rd_data, wr_data;
    emu::BankedRAM ram;

    Harness(const char* nm, int B, int D, int W)
        : banks(B), depth(D), width(W),
          clk("clk", sc_time(10, SC_NS), 0.5, sc_time(5, SC_NS), true),
          rd_en("rd_en", B), wr_en("wr_en", B),
          rd_addr("rd_addr", B), wr_addr("wr_addr", B),
          rd_data("rd_data", B), wr_data("wr_data", B),
          ram(nm, B, D, W) {
        ram.clk(clk);
        for (int b = 0; b < B; ++b) {
            ram.rd_en[b](rd_en[b]);     ram.rd_addr[b](rd_addr[b]);
            ram.rd_data[b](rd_data[b]);
            ram.wr_en[b](wr_en[b]);     ram.wr_addr[b](wr_addr[b]);
            ram.wr_data[b](wr_data[b]);
        }
        idle();
    }
    void idle() {
        for (int b = 0; b < banks; ++b) {
            rd_en[b].write(false); wr_en[b].write(false);
            rd_addr[b].write(0);   wr_addr[b].write(0);
            wr_data[b].write(Bits(width));
        }
    }
    void settle() {
        for (int i = 0; i < 8 && sc_pending_activity_at_current_time(); ++i) sc_start(SC_ZERO_TIME);
    }
    void edge() { sc_start(10, SC_NS); }

    void write(int index, const Bits& w) {
        idle();
        const int b = ram.bank_of(index);
        wr_en[b].write(true); wr_addr[b].write(ram.offset_of(index)); wr_data[b].write(w);
        edge(); idle();
    }
    // present an address and read in the SAME cycle (no edge)
    Bits read(int index) {
        idle();
        const int b = ram.bank_of(index);
        rd_en[b].write(true); rd_addr[b].write(ram.offset_of(index));
        settle();
        const Bits out = rd_data[b].read();
        idle(); settle();
        return out;
    }
};

}  // namespace

int sc_main(int, char*[]) {
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    static constexpr int B = 16, D = 40, W = 640;
    Harness h("ram", B, D, W);
    h.edge();

    // --- 1. bit-slice decode ---
    {
        std::vector<int> seen(B * D, -1);
        for (int i = 0; i < B * D; ++i) {
            const int bank = h.ram.bank_of(i), off = h.ram.offset_of(i);
            chk(bank >= 0 && bank < B && off >= 0 && off < D, "bank/offset in range");
            chk(off * B + bank == i, "offset*B + bank reconstructs the index");
            chk(seen[bank * D + off] == -1, "bit-slice decode is injective");
            seen[bank * D + off] = i;
        }
    }

    // --- 2. asynchronous read ---
    {
        const int idx = 37;   // bank 5, offset 2
        h.write(idx, mk(W, 12345));
        chk(h.read(idx) == mk(W, 12345), "written word readable within the address cycle");
    }

    // --- 3. read-during-write: old word now, new word after the edge ---
    {
        const int idx = 37, b = h.ram.bank_of(idx);
        h.idle();
        h.wr_en[b].write(true); h.wr_addr[b].write(h.ram.offset_of(idx)); h.wr_data[b].write(mk(W, 777));
        h.rd_en[b].write(true); h.rd_addr[b].write(h.ram.offset_of(idx));
        h.settle();
        chk(h.rd_data[b].read() == mk(W, 12345), "read-during-write returns the old word");
        h.edge(); h.settle();
        chk(h.rd_data[b].read() == mk(W, 777), "the new word after the edge");
        h.idle();
    }

    // --- 4. all banks in one cycle ---
    {
        for (int b = 0; b < B; ++b) h.write(7 * B + b, mk(W, 1000 + b));
        h.idle();
        for (int b = 0; b < B; ++b) { h.rd_en[b].write(true); h.rd_addr[b].write(7); }
        h.settle();
        for (int b = 0; b < B; ++b)
            chk(h.rd_data[b].read() == mk(W, 1000 + b), "bank " + std::to_string(b) + " read alongside all others");
        h.idle();
    }

    // --- 5. a disabled bank drives zero ---
    {
        h.idle();
        h.rd_en[3].write(true); h.rd_addr[3].write(7); h.settle();
        chk(h.rd_data[3].read() == mk(W, 1003), "enabled bank drives its word");
        h.rd_en[3].write(false); h.settle();
        chk(h.rd_data[3].read() == Bits(W), "disabled bank drives zero at the same address");
        h.idle();
    }

    // --- 6. out of range ---
    {
        h.idle();
        h.rd_en[0].write(true); h.rd_addr[0].write(D + 5); h.settle();
        chk(h.rd_data[0].read() == Bits(W), "out-of-range offset reads zero");
        h.idle();
    }

    // --- 7. no reset: junk stays ---
    {
        h.ram.debug_poke(2, 9, mk(W, 4242));
        chk(h.read(9 * B + 2) == mk(W, 4242), "poked junk reads back through the port");
        for (int i = 0; i < 3; ++i) h.edge();
        chk(h.ram.debug_word(2, 9) == mk(W, 4242) && h.read(7 * B + 3) == mk(W, 1003),
            "contents survive: nothing clears the array");
    }

    std::cout << (ok ? "test_banked_ram: PASS\n" : "test_banked_ram: FAIL\n");
    return ok ? 0 : 1;
}
