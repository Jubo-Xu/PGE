// rref_input_fifo.hpp - the RREF engine's input beats: assembly, buffer, send.
//
// One absorbed winner = one beat {M = push_mask, s_new = push_syndrome &
// push_mask, L_new, c_idx, named, slot = push_slot, last}; push_empty_last
// makes the empty last beat (M = s_new = L_new = 0, c_idx = one-hot(slot),
// last = 1) when the step ended without an absorbed winner after at least one
// beat.  A beat goes to the engine in its own cycle when the engine is free
// and nothing waits (bypass), else into the buffer (depth m: the next step
// cannot finish before this step's update_finish), from which beats leave in
// order, one per cycle, while the engine is free.  The engine counts as busy
// from the edge a last beat is sent until the edge of update_finish; outputs
// are 0 unless valid.  Simulation errors: push and push_empty_last together;
// a push into a full buffer with nothing leaving; update_finish while not
// waiting.
//
// Parameters:
//   width      W
//   n_obs      L bits
//   slot_bits  cluster slot width; C = 1 << slot_bits
//   m          buffer depth (beats per transaction)
#pragma once

#include <systemc>

#include <cstdint>
#include <vector>

#include "pge/named_slots.hpp"
#include "signals.hpp"

namespace emu {

SC_MODULE(RREFInputFIFO) {
    sc_core::sc_in<bool> clk;
    sc_core::sc_in<bool> rst;   // synchronous, active high
    sc_core::sc_in<bool> clear; // synchronous: clears the buffer and the waiting flag (Grow's shot_reset)

    // the winner's beat (winner cycle T)
    sc_core::sc_in<bool>     push;              // FaultCheck.absorb
    sc_core::sc_in<Bits>     push_mask;         // [width] GrowTables.winner_mask
    sc_core::sc_in<Bits>     push_syndrome;     // [width] Grow's latched syndrome
    sc_core::sc_in<Bits>     push_l_bits;       // [n_obs] FaultCheck.l_bits
    sc_core::sc_in<Bits>     push_c_idx;        // [C]     FaultCheck.c_idx
    sc_core::sc_in<Bits>     push_named;        // FaultCheck.named (the same slots as a list)
    sc_core::sc_in<bool>     push_last;         // this winner came with step_done

    // the empty last beat
    sc_core::sc_in<bool>     push_empty_last;
    sc_core::sc_in<uint32_t> push_slot;         // Grow's latched slot (every beat carries it)

    // the engine
    sc_core::sc_in<bool>  update_finish;        // RREFEngine.out_update_finish
    sc_core::sc_out<bool> valid;                // RREFEngine.in_valid
    sc_core::sc_out<bool> last;                 // RREFEngine.in_last
    sc_core::sc_out<Bits> M;                    // [width]
    sc_core::sc_out<Bits> s_new;                // [width]
    sc_core::sc_out<Bits> L_new;                // [n_obs]
    sc_core::sc_out<Bits> c_idx;                // [C]
    sc_core::sc_out<Bits> named;                // [named * (1 + slot_bits)] RREFEngine.in_named
    sc_core::sc_out<uint32_t> slot;             // RREFEngine.in_slot

    sc_core::sc_out<bool> empty;                // count == 0

    // named: entries of the slot list per beat (0 = clusters); bypass: a beat
    // arriving at an empty, free FIFO goes to the engine in the same cycle
    // (default), else every beat is stored first (one cycle later).
    RREFInputFIFO(sc_core::sc_module_name nm, int width, int n_obs, int slot_bits, int clusters, int m,
                  int named = 0, bool bypass = true);

    int width() const { return width_; }
    int depth() const { return m_; }

    // tests and debug only
    uint32_t peek_count() const   { return count_.read(); }
    bool     peek_waiting() const { return waiting_.read(); }

  private:
    struct Beat {
        Bits M, s_new, L_new, c_idx, named;
        uint32_t slot = 0;
        bool last = false;
    };
    Beat live_beat() const;   // the beat push / push_empty_last describes
    bool bypass() const;      // live beat goes straight to the engine
    bool send() const;        // valid this cycle

    void comb();   // valid and the beat outputs
    void tick();   // store, send, waiting_update_finish, checks

    const int width_, n_obs_, slot_bits_, clusters_, m_, named_;
    const bool bypass_enabled_;

    // the buffer
    sc_core::sc_vector<sc_core::sc_signal<Bits>> buf_M_, buf_s_new_, buf_L_new_, buf_c_idx_, buf_named_;  // [m]
    sc_core::sc_vector<sc_core::sc_signal<bool>> buf_last_;                                   // [m]
    sc_core::sc_vector<sc_core::sc_signal<uint32_t>> buf_slot_;                               // [m]
    sc_core::sc_signal<uint32_t> wr_idx_, rd_idx_, count_;

    sc_core::sc_signal<bool> waiting_;   // waiting_update_finish
};

}  // namespace emu
