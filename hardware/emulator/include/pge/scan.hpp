// scan.hpp - the whole candidate scan of one grow step: m winners, in order.
//
// One step_start with the cluster's checks and has_available gives up to m
// winners, one per sweep, each the smallest (vw, fault) over the step's
// boundary with every earlier winner excluded (ClusteringJITHardware
// ._select_candidates; checked on the compiler's tables by
// hardware/verification/pge/ref_scan.py).  B BankCandidates, B
// ExclusionLists, BoundaryStepper, MinTree, RunningMin, FaultWords plus a
// winner counter and a busy flag.
//
// Timing: sweep 1 issues in the step_start cycle (boundary = cluster_checks &
// has_available fed directly, latched for later sweeps; the exclusion words
// are forced to zero in that cycle); in a winner cycle winner_valid, the fault
// words, the exclusion add and the next sweep_start coincide (no gap);
// step_done pulses with the final winner_valid (the m-th found winner or the
// first empty sweep).  The marker is taken from bank 0 and checked against
// the other banks in simulation.
//
// Parameters:
//   banks, depth            geometry; width = banks*depth
//   dmax, entries           available-word width, store depth per bank
//   n_fault, fid_bits       fault count and id width
//   weight_bits, vw_bits    number system (quantization_hardware.py)
//   m                       sweeps per step (bits_per_step)
//   slots, index_bits, pos_bits, info_bits   the compiler's fault words
//   min_tree_stages         MinTree pipelining
#pragma once

#include <systemc>

#include <cstdint>
#include <string>
#include <vector>

#include "pge/bank_candidate.hpp"
#include "pge/boundary_stepper.hpp"
#include "pge/exclusion_list.hpp"
#include "pge/fault_words.hpp"
#include "pge/min_tree.hpp"
#include "pge/running_min.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(Scan) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high

    sc_core::sc_in<bool> step_start;
    sc_core::sc_in<Bits> cluster_checks;    // [width]
    sc_core::sc_in<Bits> has_available;     // [width]

    // external per-bank tables, asynchronous, addressed by rd_offset
    sc_core::sc_vector<sc_core::sc_out<uint32_t>> rd_offset;        // [banks]
    sc_core::sc_vector<sc_core::sc_in<Bits>>      available_word;   // [banks][dmax]
    sc_core::sc_vector<sc_core::sc_in<uint32_t>>  dp_word;          // [banks]

    // the winner stream
    sc_core::sc_out<bool>     winner_valid;
    sc_core::sc_out<bool>     winner_found;
    sc_core::sc_out<uint32_t> winner_fault;
    sc_core::sc_out<uint32_t> winner_vw;
    sc_core::sc_out<Bits>     winner_checks;      // the fault_to_checks word
    sc_core::sc_out<Bits>     winner_positions;   // the fault_positions word
    sc_core::sc_out<Bits>     winner_info;        // the fault_info word
    sc_core::sc_out<bool>     step_done;
    sc_core::sc_out<bool>     busy;

    Scan(sc_core::sc_module_name nm, int banks, int depth, int dmax, int entries,
         int n_fault, int fid_bits, int weight_bits, int vw_bits, int m,
         int slots, int index_bits, int pos_bits, int info_bits,
         int min_tree_stages);

    // config-time init: the compiler's files
    void load_bank(int b, const std::string& base_path, const std::string& fault_path,
                   const std::string& weight_path, const std::string& fmt);
    void load_fault_tables(const std::string& checks_path, const std::string& positions_path,
                           const std::string& info_path, const std::string& fmt);

    int banks() const { return banks_; }
    int width() const { return width_; }
    int m()     const { return m_; }

  private:
    void comb();    // boundary, exclusion force-to-zero, winner decode, next sweep
    void tick();    // latch, counter, busy, use_cache

    int banks_, depth_, width_, dmax_, m_, slots_, index_bits_, pos_bits_, bank_bits_;

    // --- submodules ---
    BoundaryStepper                stepper_;
    sc_core::sc_vector<BankCandidate> bank_;
    sc_core::sc_vector<ExclusionList> excl_;
    MinTree                        tree_;
    RunningMin                     rmin_;
    FaultWords                     words_;

    // --- stepper ---
    sc_core::sc_signal<bool> sweep_start_;
    sc_core::sc_signal<Bits> boundary_now_;          // the mask the stepper walks
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> issue_offset_;
    sc_core::sc_signal<Bits> issue_valid_;
    sc_core::sc_signal<bool> last_issue_, stepper_busy_;

    // --- banks ---
    sc_core::sc_vector<sc_core::sc_signal<bool>>     bank_in_valid_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> bank_rd_offset_;
    sc_core::sc_vector<sc_core::sc_signal<Bits>>     bank_excluded_;       // forced to 0 on step_start
    sc_core::sc_vector<sc_core::sc_signal<Bits>>     excl_word_;           // raw from the lists
    sc_core::sc_vector<sc_core::sc_signal<bool>>     cand_valid_, bank_last_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> cand_vw_, cand_fault_;
    sc_core::sc_signal<Bits>                         cand_valid_bits_;
    sc_core::sc_signal<bool>                         use_cache_;

    // --- exclusion lists ---
    sc_core::sc_signal<bool>                         excl_clear_;
    sc_core::sc_vector<sc_core::sc_signal<bool>>     add_valid_, excl_full_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> add_offset_, add_position_;

    // --- tree / running min / words ---
    sc_core::sc_signal<bool>     tree_valid_, tree_last_;
    sc_core::sc_signal<uint32_t> tree_vw_, tree_fault_;
    sc_core::sc_signal<bool>     fetch_valid_, rm_winner_valid_, rm_found_;
    sc_core::sc_signal<uint32_t> fetch_fault_, rm_vw_, rm_fault_;
    sc_core::sc_signal<bool>     word_valid_;
    sc_core::sc_signal<uint32_t> word_fault_;
    sc_core::sc_signal<Bits>     word_checks_, word_positions_, word_info_;

    // --- state machine: S_IDLE (step_start -> S_SWEEPING, sweep 1 in that cycle);
    // S_SWEEPING (at winner_valid the next sweep starts, or step_done -> S_IDLE) ---
    enum State { S_IDLE = 0, S_SWEEPING = 1 };
    sc_core::sc_signal<int>      state_;
    sc_core::sc_signal<Bits>     boundary_;      // latched for sweeps 2..m
    sc_core::sc_signal<int>      found_;         // winners found this step
    sc_core::sc_signal<bool>     starting_;      // the step_start cycle (comb -> tick)
    sc_core::sc_signal<bool>     done_now_;      // the step's final winner cycle (comb -> tick)
};

}  // namespace emu
