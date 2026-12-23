// test_regfile_ram.cpp - unit test for RegFileRAM.
//
// Checks write / read on both ports, read-during-write (old word before the
// edge), wr_en low, random traffic against a software copy, load_mem_file,
// and a one-port instance.
#include <systemc>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "lib/regfile_ram.hpp"
#include "signals.hpp"

using namespace sc_core;
using emu::Bits;

namespace {

bool all_passed = true;
void chk(bool c, const std::string& what) {
    if (!c) { all_passed = false; std::cout << "  FAIL: " << what << "\n"; }
}

Bits word(uint32_t v, int width) {
    Bits b(width);
    for (int i = 0; i < width; ++i) b[i] = (v >> i) & 1;
    return b;
}

struct Harness {
    sc_clock clk;
    sc_signal<bool> wr_en;
    sc_signal<uint32_t> wr_addr, rd_addr_b;
    sc_signal<Bits> wr_data, rd_data_a, rd_data_b;
    emu::RegFileRAM dut;

    Harness(const char* nm, int depth, int width, int ports)
        : clk((std::string(nm) + "_clk").c_str(), sc_time(10, SC_NS), 0.5,
              sc_time(5, SC_NS), true),
          dut(nm, depth, width, ports) {
        dut.clk(clk);
        dut.wr_en(wr_en); dut.wr_addr(wr_addr); dut.wr_data(wr_data);
        dut.rd_data_a(rd_data_a);
        // port B is bound either way; the 1-port instance never drives rd_data_b
        dut.rd_addr_b(rd_addr_b); dut.rd_data_b(rd_data_b);
        wr_en.write(false); wr_data.write(Bits(width));
    }
    // zero-time deltas only, so every edge() crosses exactly one posedge
    void settle() { sc_start(SC_ZERO_TIME); sc_start(SC_ZERO_TIME); }
    void edge()   { sc_start(10, SC_NS); }
};

}  // namespace

int sc_main(int, char*[]) {
    // the second delta of settle() may have nothing to do (W571, benign)
    sc_report_handler::set_actions(SC_ID_NO_SC_START_ACTIVITY_, SC_DO_NOTHING);
    const int DEPTH = 16, WIDTH = 8;
    Harness h2("ram2", DEPTH, WIDTH, 2);
    Harness h1("ram1", DEPTH, WIDTH, 1);

    // --- 1. write then read on both ports ---
    h2.wr_en.write(true); h2.wr_addr.write(5); h2.wr_data.write(word(0xA5, WIDTH));
    h2.edge();
    h2.wr_en.write(false);
    h2.wr_addr.write(5); h2.rd_addr_b.write(5); h2.settle();
    chk(h2.rd_data_a.read() == word(0xA5, WIDTH), "port A reads back the written word");
    chk(h2.rd_data_b.read() == word(0xA5, WIDTH), "port B reads the written word");
    h2.rd_addr_b.write(6); h2.settle();
    chk(h2.rd_data_b.read() == word(0, WIDTH), "unwritten word is zero");

    // --- 2. read-during-write returns the OLD word, then the new one ---
    h2.wr_en.write(true); h2.wr_addr.write(5); h2.wr_data.write(word(0x3C, WIDTH));
    h2.rd_addr_b.write(5); h2.settle();
    chk(h2.rd_data_a.read() == word(0xA5, WIDTH), "port A: old word before the edge");
    chk(h2.rd_data_b.read() == word(0xA5, WIDTH), "port B: old word before the edge");
    h2.edge();
    chk(h2.rd_data_a.read() == word(0x3C, WIDTH), "port A: new word after the edge");
    chk(h2.rd_data_b.read() == word(0x3C, WIDTH), "port B: new word after the edge");
    h2.wr_en.write(false);

    // --- 3. wr_en low: nothing changes ---
    h2.wr_data.write(word(0xFF, WIDTH)); h2.edge();
    chk(h2.rd_data_a.read() == word(0x3C, WIDTH), "wr_en low leaves the word alone");

    // --- 4. random traffic against a software copy ---
    {
        std::mt19937 rng(20261015);
        std::vector<uint32_t> model(DEPTH, 0);
        model[5] = 0x3C;
        for (int t = 0; t < 500; ++t) {
            const uint32_t wa = rng() % DEPTH, rb = rng() % DEPTH, wd = rng() & 0xFF;
            const bool we = (rng() % 3) != 0;
            h2.wr_en.write(we); h2.wr_addr.write(wa); h2.wr_data.write(word(wd, WIDTH));
            h2.rd_addr_b.write(rb); h2.settle();
            chk(h2.rd_data_a.read() == word(model[wa], WIDTH), "random: port A before edge t=" + std::to_string(t));
            chk(h2.rd_data_b.read() == word(model[rb], WIDTH), "random: port B before edge t=" + std::to_string(t));
            h2.edge();
            if (we) model[wa] = wd;
            chk(h2.rd_data_a.read() == word(model[wa], WIDTH), "random: port A after edge t=" + std::to_string(t));
            chk(h2.rd_data_b.read() == word(model[rb], WIDTH), "random: port B after edge t=" + std::to_string(t));
        }
        h2.wr_en.write(false);
    }

    // --- 5. load_mem_file ---
    {
        std::ofstream f("regfile_ram_test.mem");
        for (int i = 0; i < DEPTH; ++i) {
            for (int b = WIDTH - 1; b >= 0; --b) f << (((i * 17 + 3) >> b) & 1);
            f << "\n";
        }
    }
    h2.dut.load_mem_file("regfile_ram_test.mem", "bin");
    for (int i = 0; i < DEPTH; ++i) {
        h2.rd_addr_b.write(i); h2.wr_addr.write(i); h2.settle();
        chk(h2.rd_data_b.read() == word((i * 17 + 3) & 0xFF, WIDTH), "mem file word " + std::to_string(i) + " on B");
        chk(h2.rd_data_a.read() == word((i * 17 + 3) & 0xFF, WIDTH), "mem file word " + std::to_string(i) + " on A");
    }

    // --- 6. one-port instance ---
    chk(h1.dut.read_ports() == 1, "read_ports() reports 1");
    h1.wr_en.write(true); h1.wr_addr.write(9); h1.wr_data.write(word(0x5A, WIDTH)); h1.edge();
    h1.wr_en.write(false); h1.wr_addr.write(9); h1.settle();
    chk(h1.rd_data_a.read() == word(0x5A, WIDTH), "1-port: port A read-back");
    h1.wr_addr.write(10); h1.settle();
    chk(h1.rd_data_a.read() == word(0, WIDTH), "1-port: other word untouched");

    std::cout << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}
