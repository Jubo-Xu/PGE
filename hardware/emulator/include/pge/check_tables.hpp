// check_tables.hpp - one bank's per-check tables: available bits, dp, owner.
//
// Distributed-RAM tables addressed by the bank-local check offset:
//   available   [depth] x dmax       1 bit per (check, position), 1 = unabsorbed
//   dp          [depth] x vw_bits    min vw over absorbed faults adjacent to the check
//   check_owner [depth] x slot_bits  slot of the cluster that owns the check
// plus the compiler's available image (ROM) the reset walk copies from.
// Reads are asynchronous (scan at rd_offset, fault check at owner_offset);
// owner validity lives in the top's owned_checks plane.  One write per cycle,
// landing at the edge: walk (available = image, dp = inf, owner = 0), update
// (clear the position bit, dp = min(dp, vw), owner = slot; upd_still_available
// = the new word is non-zero) or seed (dp = 0, owner = slot); two in one cycle
// is a simulation error.  No reset: the walk restores the tables each shot.
//
// Parameters:
//   depth       checks in this bank
//   dmax        width of an available word (max check degree)
//   vw_bits     dp word width; all-ones = infinity
//   slot_bits   owner word width (log2 of the cluster slots)
#pragma once

#include <systemc>

#include <cstdint>
#include <string>
#include <vector>

#include "lib/regfile_ram.hpp"
#include "lib/regfile_rom.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(CheckTables) {
    sc_core::sc_in<bool> clk;

    // scan read (asynchronous)
    sc_core::sc_in<uint32_t>  rd_offset;
    sc_core::sc_out<Bits>     available_word;   // [dmax]
    sc_core::sc_out<uint32_t> dp_word;

    // owner read (asynchronous)
    sc_core::sc_in<uint32_t>  owner_offset;
    sc_core::sc_out<uint32_t> owner_slot;

    // update: one absorbed winner's check in this bank
    sc_core::sc_in<bool>     upd_valid;
    sc_core::sc_in<uint32_t> upd_offset;
    sc_core::sc_in<uint32_t> upd_position;
    sc_core::sc_in<uint32_t> upd_vw;
    sc_core::sc_in<uint32_t> upd_slot;
    sc_core::sc_out<bool>    upd_still_available;

    // seed
    sc_core::sc_in<bool>     seed_valid;
    sc_core::sc_in<uint32_t> seed_offset;
    sc_core::sc_in<uint32_t> seed_slot;

    // reset walk
    sc_core::sc_in<bool>     walk_valid;
    sc_core::sc_in<uint32_t> walk_offset;

    CheckTables(sc_core::sc_module_name nm, int depth, int dmax, int vw_bits, int slot_bits);

    // config-time init of the available image
    void load_image(const std::vector<Bits>& words);
    void load_image_mem_file(const std::string& path, const std::string& fmt);

    int depth() const { return depth_; }
    int dmax()  const { return dmax_; }

    // tests and debug only
    Bits     peek_available(uint32_t o) const { return available_.peek(o); }
    uint32_t peek_dp(uint32_t o) const;
    uint32_t peek_owner(uint32_t o) const;

  private:
    void comb();     // write mux + read outputs
    void check();    // clocked: protocol checks only

    const int depth_, dmax_, vw_bits_, slot_bits_;

    RegFileRAM available_;   // 2 ports: A = write + read-back, B = scan
    RegFileRAM dp_;          // 2 ports: A = write + read-back, B = scan
    RegFileRAM owner_;       // 2 ports: A = write + read-back, B = fault check
    RegFileROM image_;       // addressed by walk_offset

    // wires between the mux and the tables
    sc_core::sc_signal<uint32_t> wr_addr_;        // one address for all three
    sc_core::sc_signal<bool>     avail_wr_en_, dp_wr_en_, owner_wr_en_;
    sc_core::sc_signal<Bits>     avail_wr_data_, dp_wr_data_, owner_wr_data_;
    sc_core::sc_signal<Bits>     avail_old_, dp_old_, owner_old_;   // port A read-back
    sc_core::sc_signal<Bits>     avail_rd_b_, dp_rd_b_, owner_rd_b_;
    sc_core::sc_signal<Bits>     image_data_;
};

}  // namespace emu
