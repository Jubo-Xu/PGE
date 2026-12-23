// grow.hpp - the grow block: one seed or one grow step of one cluster.
//
// Wires GrowTables (tables, lookup, update, walk), Scan (the m-winner stream
// of a step), FaultCheck (the per-winner decision), RREFInputFIFO (beat
// assembly) and RREFEngine (the transaction); keeps the per-step registers
// and decides done.  Golden model: ClusteringJITHardware._grow_one_step
// (seed = _init_each_cluster without the engine); round feeding, pauses and
// the over-grow budget live in the top.
//
// Protocol: seed_valid and start are exclusive, neither while busy, each read
// in its own cycle only (paused / unpause_round stay live).  rst or shot_reset
// start the walk (busy); shot_reset also resets the engine and clears the
// FIFO.  Seed: one cycle, visible in owned_checks the next, no done.  Step:
// Scan issues sweep 1 in the start cycle; in each winner cycle T the lookup,
// FaultCheck, table update (lands T+1) and FIFO push happen together; done =
// the engine's out_valid (2 cycles after its last accepted beat) when a beat
// was sent, else the cycle after the final winner with prev_cluster_valid
// echoed.  With done: n_logical = the global N_L, merged_clusters, pause_req /
// pause_round, stuck = no winner && !pause_req && !prev_cluster_valid; results
// are 0 otherwise.  The next start or seed may come the cycle after done.
// Simulation errors: start or seed while busy or in one cycle; a slot >= C.
#pragma once

#include <systemc>

#include <cstdint>
#include <string>

#include "pge/fault_check.hpp"
#include "pge/grow_tables.hpp"
#include "pge/rref/rref_engine.hpp"
#include "pge/rref_input_fifo.hpp"
#include "pge/scan.hpp"
#include "signals.hpp"

namespace emu {

struct GrowParams {
    // geometry
    int width = 256;          // W = banks * depth
    int banks = 16;           // scan / table banks
    int dmax = 35;            // available word width
    int entries = 531;        // per-bank store depth
    int n_fault = 2232;
    int fid_bits = 12;
    int weight_bits = 16;
    int vw_bits = 16;
    int m = 4;                // winners per step = beats per transaction
    int slot_bits = 6;        // slot index width
    int clusters = 0;         // C, cluster slots (<= 1 << slot_bits); 0 = 1 << slot_bits
    int checks_per_fault = 6;
    int index_bits = 8;       // log2 width
    int pos_bits = 6;
    int n_obs = 1;
    int round_bits = 8;
    int min_tree_stages = 0;
    int rref_banks = 16;      // M_T store geometry; rref_banks * rref_depth = width
    int rref_depth = 16;
    int stage2_steps = 0;     // RREF classify steps per clock cycle; must divide m; 0 = m
    bool fifo_bypass = true;  // RREF input FIFO: same-cycle pass-through of the first beat
    bool late_verdict = false; // RREF verdict one cycle after the pivots (stage 2 validity test from registers)
};

// C of a parameter set: the explicit slot count, else every slot the index width allows.
inline int clusters_of(const GrowParams& p) { return p.clusters > 0 ? p.clusters : 1 << p.slot_bits; }

SC_MODULE(Grow) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high; starts a walk

    sc_core::sc_in<bool> shot_reset;

    // seed
    sc_core::sc_in<bool>     seed_valid;
    sc_core::sc_in<uint32_t> seed_check;
    sc_core::sc_in<uint32_t> seed_slot;

    // step
    sc_core::sc_in<bool>     start;
    sc_core::sc_in<uint32_t> start_slot;
    sc_core::sc_in<uint32_t> current_round;
    sc_core::sc_in<Bits>     syndrome;            // [width]
    sc_core::sc_in<bool>     prev_cluster_valid;  // the sequencer's stored verdict for start_slot
    sc_core::sc_vector<sc_core::sc_in<bool>>     paused;          // [C]
    sc_core::sc_vector<sc_core::sc_in<uint32_t>> unpause_round;   // [C]

    // continuous
    sc_core::sc_out<bool> busy;
    sc_core::sc_out<Bits> owned_checks;           // [width]

    // result, valid with done only
    sc_core::sc_out<bool>     done;
    sc_core::sc_out<bool>     cluster_valid;
    sc_core::sc_out<uint32_t> n_logical;
    sc_core::sc_out<Bits>     merged_clusters;    // [C]
    sc_core::sc_out<bool>     pause_req;
    sc_core::sc_out<uint32_t> pause_round;
    sc_core::sc_out<bool>     stuck;

    Grow(sc_core::sc_module_name nm, const GrowParams& p);

    // config-time init: the compiler's files
    void load_bank(int b, const std::string& base_path, const std::string& fault_path,
                   const std::string& weight_path, const std::string& available_path,
                   const std::string& fmt);
    void load_fault_tables(const std::string& checks_path, const std::string& positions_path,
                           const std::string& info_path, const std::string& fmt);
    void load_has_available_image(const std::string& path, const std::string& fmt);

    const GrowParams& params() const { return p_; }

    // tests and debug only
    GrowTables&       tables()       { return tables_; }
    const GrowTables& tables() const { return tables_; }
    const Scan&       scan() const   { return scan_; }     // the winner stream
    const FaultCheck& check() const  { return check_; }    // absorb per winner
    const RREFInputFIFO& fifo() const { return fifo_; }
    const RREFEngine& engine() const { return engine_; }
    int               peek_state() const { return state_.read(); }

  private:
    void comb();   // slot mux, submodule inputs, result outputs
    void tick();   // the state machine and the per-step registers

    const GrowParams p_;
    const int clusters_;

    // --- submodules ---
    GrowTables    tables_;
    Scan          scan_;
    FaultCheck    check_;
    RREFInputFIFO fifo_;
    RREFEngine    engine_;

    // --- state machine ---
    //   S_IDLE         accepts start and seed
    //   S_STEPPING     start cycle .. Scan's step_done
    //   S_WAIT_RESULT  step_done .. done
    enum State { S_IDLE = 0, S_STEPPING = 1, S_WAIT_RESULT = 2 };
    sc_core::sc_signal<int> state_;

    // latched at start
    sc_core::sc_signal<uint32_t> slot_r_, round_r_;
    sc_core::sc_signal<Bits>     syndrome_r_;
    sc_core::sc_signal<bool>     prev_valid_r_;
    // per step
    sc_core::sc_signal<bool>     sent_a_beat_, found_any_, pause_req_r_, done_no_beat_;
    sc_core::sc_signal<Bits>     partners_r_;       // [C]
    sc_core::sc_signal<uint32_t> pause_round_r_;
    // across steps
    sc_core::sc_signal<uint32_t> n_logical_r_;

    // --- wires between the submodules (named by source.port) ---
    sc_core::sc_signal<bool>     tables_walk_busy_;
    sc_core::sc_signal<uint32_t> tables_slot_;        // start ? start_slot : slot_r
    sc_core::sc_signal<Bits>     tables_cluster_row_, tables_has_available_, tables_owned_checks_;
    sc_core::sc_signal<Bits>     tables_winner_mask_;
    sc_core::sc_vector<sc_core::sc_signal<bool>>     tables_owner_valid_;   // [banks]
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> tables_owner_slot_;    // [banks]
    sc_core::sc_signal<bool>     tables_upd_valid_;
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> scan_rd_offset_;       // [banks]
    sc_core::sc_vector<sc_core::sc_signal<Bits>>     tables_available_word_;// [banks]
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> tables_dp_word_;       // [banks]

    sc_core::sc_signal<bool>     scan_winner_valid_, scan_winner_found_, scan_step_done_, scan_busy_;
    sc_core::sc_signal<uint32_t> scan_winner_fault_, scan_winner_vw_;
    sc_core::sc_signal<Bits>     scan_winner_checks_, scan_winner_positions_, scan_winner_info_;

    sc_core::sc_signal<bool>     check_future_, check_absorb_, check_pause_valid_;
    sc_core::sc_signal<Bits>     check_partners_, check_c_idx_, check_l_bits_, check_named_;
    sc_core::sc_signal<uint32_t> check_pause_round_;

    sc_core::sc_signal<bool>     fifo_push_, fifo_push_empty_last_;
    sc_core::sc_signal<bool>     fifo_valid_, fifo_last_, fifo_empty_;
    sc_core::sc_signal<Bits>     fifo_M_, fifo_s_new_, fifo_L_new_, fifo_c_idx_, fifo_named_;
    sc_core::sc_signal<uint32_t> fifo_slot_;

    sc_core::sc_signal<bool>     engine_rst_;         // rst | shot_reset
    sc_core::sc_signal<bool>     engine_out_valid_, engine_cluster_valid_, engine_update_finish_;
    sc_core::sc_signal<uint32_t> engine_n_logical_;
    sc_core::sc_signal<Bits>     engine_c_idx_;
};

}  // namespace emu
