// grow_tables.hpp - the grow block's tables and every write to them.
//
// Per bank: CheckTables (available, dp, check_owner RAM), restored by the
// ResetWalker at every shot.  Global registers: has_available[W],
// owned_checks[W], check_slot[W] (live slot owning each check; a cluster's
// row is {k : owned_checks[k] && check_slot[k] == c}, merge = relabel) and
// merged_into[C].  Check index k = offset * banks + bank; a fault word holds
// at most one entry per bank.
//
// Timing: walk = DEPTH cycles after rst / shot_reset; seed one cycle, visible
// the next; lookup combinational on winner_checks; update issued in the
// winner cycle T, captured, applied in T+1, visible in T+2 (next lookup at
// T+3); reads combinational, a read in a write cycle sees the old value.
// Simulation errors: seed or update while walk_busy or in one cycle; two
// fault-word entries in one bank; an update in the cycle right after one.
#pragma once

#include <systemc>

#include <cstdint>
#include <string>
#include <vector>

#include "lib/regfile_rom.hpp"
#include "pge/check_tables.hpp"
#include "pge/reset_walker.hpp"
#include "pge/named_slots.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(GrowTables) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high; starts a walk

    // walk
    sc_core::sc_in<bool>  shot_reset;
    sc_core::sc_out<bool> walk_busy;

    // scan reads (asynchronous)
    sc_core::sc_vector<sc_core::sc_in<uint32_t>>  rd_offset;        // [banks]
    sc_core::sc_vector<sc_core::sc_out<Bits>>     available_word;   // [banks][dmax]
    sc_core::sc_vector<sc_core::sc_out<uint32_t>> dp_word;          // [banks]

    // the cluster being grown: cluster_row read target and update target
    sc_core::sc_in<uint32_t> slot;
    sc_core::sc_out<Bits>    cluster_row;     // [width]
    sc_core::sc_out<Bits>    has_available;   // [width]
    sc_core::sc_out<Bits>    owned_checks;    // [width]

    // seed
    sc_core::sc_in<bool>     seed_valid;
    sc_core::sc_in<uint32_t> seed_check;      // global check index
    sc_core::sc_in<uint32_t> seed_slot;

    // lookup (asynchronous) on the winner's words
    sc_core::sc_in<Bits> winner_checks;       // [checks_per_fault * (1 + index_bits)]
    sc_core::sc_in<Bits> winner_positions;    // [checks_per_fault * pos_bits]
    sc_core::sc_vector<sc_core::sc_out<bool>>     owner_valid;   // [checks_per_fault] per fault-word entry
    sc_core::sc_vector<sc_core::sc_out<uint32_t>> owner_slot;    // [checks_per_fault]
    sc_core::sc_out<Bits>                         winner_mask;   // [width]

    // update of the winner on winner_checks / winner_positions
    sc_core::sc_in<bool>     upd_valid;
    sc_core::sc_in<uint32_t> upd_vw;
    // FaultCheck.named: the partner slots (plus the grown slot, harmless here)
    sc_core::sc_in<Bits>     upd_named;       // [(checks_per_fault + 1) * (1 + slot_bits)]

    GrowTables(sc_core::sc_module_name nm, int width, int banks, int dmax,
               int vw_bits, int slot_bits, int clusters, int checks_per_fault,
               int index_bits, int pos_bits);

    // config-time init
    void load_bank_image(int b, const std::vector<Bits>& words);
    void load_bank_image_mem_file(int b, const std::string& path, const std::string& fmt);
    void load_has_available_image(const Bits& word);
    void load_has_available_image_mem_file(const std::string& path, const std::string& fmt);

    int width() const { return width_; }
    int banks() const { return banks_; }
    int depth() const { return depth_; }
    int clusters() const { return clusters_; }

    // tests and debug only
    Bits     peek_available(int b, uint32_t o) const { return bank_[b].peek_available(o); }
    uint32_t peek_dp(int b, uint32_t o) const        { return bank_[b].peek_dp(o); }
    uint32_t peek_owner(int b, uint32_t o) const     { return bank_[b].peek_owner(o); }
    Bits     peek_has_available() const              { return has_available_.read(); }
    Bits     peek_owned_checks() const               { return owned_checks_.read(); }
    Bits     peek_cluster_checks(uint32_t c) const   { return row_of(c); }
    uint32_t peek_merged_into(uint32_t c) const      { return merged_into_[c].read(); }

  private:
    // the per-bank split of a fault word
    struct Split {
        std::vector<bool>     has_check;   // [banks]
        std::vector<uint32_t> offset;      // [banks]
        std::vector<uint32_t> position;    // [banks]
        std::vector<int>      entry_bank;  // [checks_per_fault] bank of entry i, -1 = no check
        Bits                  mask;        // [width]
    };
    Split split(const Bits& checks, const Bits& positions, bool report) const;

    Bits row_of(uint32_t c) const;   // {k : owned_checks[k] && check_slot[k] == c}

    void comb();    // live split, lookup, winner_mask, bank commands, outputs
    void tick();    // walk start, seed, update capture, update apply, checks

    const int width_, banks_, depth_, dmax_, vw_bits_, slot_bits_, clusters_;
    const int checks_per_fault_, index_bits_, pos_bits_;

    sc_core::sc_vector<CheckTables> bank_;
    ResetWalker                     walker_;
    RegFileROM                      has_available_image_;   // depth 1

    // registers
    sc_core::sc_signal<Bits>                         has_available_;    // [width]
    sc_core::sc_signal<Bits>                         owned_checks_;     // [width]
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> check_slot_;       // [width]
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> merged_into_;      // [C]
    // the update register
    sc_core::sc_signal<bool>     u_valid_;
    sc_core::sc_signal<Bits>     u_checks_, u_positions_, u_named_;
    sc_core::sc_signal<uint32_t> u_vw_, u_slot_;

    // walker wires
    sc_core::sc_signal<bool>     walk_valid_, walk_done_;
    sc_core::sc_signal<uint32_t> walk_offset_;
    sc_core::sc_signal<uint32_t> image_addr_;   // constant 0
    sc_core::sc_signal<Bits>     image_word_;

    // per-bank wires (comb -> bank, bank -> comb)
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> bank_owner_offset_, bank_owner_slot_;
    sc_core::sc_vector<sc_core::sc_signal<bool>>     bank_upd_valid_, bank_still_available_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> bank_upd_offset_, bank_upd_position_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> bank_upd_vw_, bank_upd_slot_;
    sc_core::sc_vector<sc_core::sc_signal<bool>>     bank_seed_valid_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> bank_seed_offset_, bank_seed_slot_;
};

}  // namespace emu
