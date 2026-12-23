// bank_candidate.hpp - one bank's scan datapath: a check in, a candidate out.
//
// For the check the stepper issues (in_offset): eligible = available &
// ~excluded, its lowest set bit is the check's cheapest unabsorbed, unpicked
// fault (rows are sorted); fault id and weight are read at base + position
// from the bank's block RAMs; cand_vw = weight widened to vw plus dp
// (all-ones = inf, absorbing; saturating at all-ones - 1; must match
// quantization_hardware.py).  No candidate when the check was not valid or
// eligible is zero.  dp comes from the external table while use_cache is 0
// (sweep 1, each value copied into the cache) and from the cache while it is
// 1 (sweeps 2..m), so a step selects from a frozen snapshot.  in_last rides
// along and comes out as out_last with that check's candidate slot.
//
// Latency 2: cycle 0 issue (reads, isolate, address), cycle 1 store data and
// add, outputs registered on the second edge.  rst clears the valid bits in
// flight; the memories are not reset.
//
// Parameters:
//   depth        checks per bank (offset range)
//   dmax         width of an available-bits word (max check degree)
//   entries      words in each store
//   fid_bits     fault-id width
//   weight_bits  stored weight width
//   vw_bits      vw / dp width (>= weight_bits)
#pragma once

#include <systemc>

#include <cstdint>
#include <string>
#include <vector>

#include "lib/regfile_ram.hpp"
#include "lib/regfile_rom.hpp"
#include "lib/sync_rom.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(BankCandidate) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    // --- from the stepper / control ---
    sc_core::sc_in<bool>     in_valid;     // this bank has a check this cycle
    sc_core::sc_in<uint32_t> in_offset;    // its offset within the bank
    sc_core::sc_in<bool>     in_last;      // end-of-sweep marker
    sc_core::sc_in<bool>     use_cache;    // 0: read real dp and fill the cache; 1: read the cache

    // --- external asynchronous tables, addressed by rd_offset (= in_offset) ---
    sc_core::sc_out<uint32_t> rd_offset;
    sc_core::sc_in<Bits>      available_word;   // [dmax]
    sc_core::sc_in<uint32_t>  dp_word;          // real dp
    sc_core::sc_in<Bits>      excluded_word;    // [dmax], from this bank's ExclusionList

    // --- to the minimum tree ---
    sc_core::sc_out<bool>     cand_valid;
    sc_core::sc_out<uint32_t> cand_vw;
    sc_core::sc_out<uint32_t> cand_fault;
    sc_core::sc_out<bool>     out_last;

    BankCandidate(sc_core::sc_module_name nm, int depth, int dmax, int entries,
                  int fid_bits, int weight_bits, int vw_bits);

    // config-time init: the compiler's per-bank files
    void load_base(const std::vector<uint32_t>& base);
    void load_entries(const std::vector<uint32_t>& fault_ids,
                      const std::vector<uint32_t>& weights);
    void load_mem_files(const std::string& base_path, const std::string& fault_path,
                        const std::string& weight_path, const std::string& fmt);

    static constexpr int latency() { return 2; }

    // tests and debug only
    uint32_t debug_cache(uint32_t offset) const;

  private:
    void issue();    // combinational, cycle 0: reads, isolate, encode, store address
    void tick();     // clocked: pipeline registers, cache write, outputs

    uint32_t weight_to_vw(uint32_t w) const;
    uint32_t vw_add(uint32_t a, uint32_t b) const;

    int depth_, dmax_, entries_, fid_bits_, weight_bits_, vw_bits_;
    uint32_t weight_inf_, vw_inf_, vw_max_finite_;

    // --- submodules ---
    RegFileROM  base_;          // [depth] x addr bits
    RegFileRAM  dp_cache_;      // [depth] x vw_bits, one port
    SyncROM     fault_store_;   // [entries] x fid_bits
    SyncROM     weight_store_;  // [entries] x weight_bits

    // --- wiring to the submodules ---
    sc_core::sc_signal<Bits>     base_data_;
    sc_core::sc_signal<bool>     cache_wr_en_;
    sc_core::sc_signal<Bits>     cache_wr_data_, cache_rd_data_;
    sc_core::sc_signal<uint32_t> cache_addr_b_;              // unused port B, tied
    sc_core::sc_signal<Bits>     cache_rd_data_b_;
    sc_core::sc_signal<bool>     store_en_;
    sc_core::sc_signal<uint32_t> store_addr_;
    sc_core::sc_signal<Bits>     fault_data_, weight_data_;
    sc_core::sc_signal<bool>     fault_valid_, weight_valid_;

    // --- cycle-0 -> cycle-1 pipeline register ---
    sc_core::sc_signal<bool>     p_valid_;    // a store read is in flight
    sc_core::sc_signal<uint32_t> p_dp_;       // the dp to add
    sc_core::sc_signal<bool>     p_last_;
};

}  // namespace emu
