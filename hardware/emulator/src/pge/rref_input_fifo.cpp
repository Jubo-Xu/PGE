// rref_input_fifo.cpp - see rref_input_fifo.hpp.
#include "pge/rref_input_fifo.hpp"

#include "log.hpp"

namespace emu {

namespace {
// copy of b resized to n bits (undriven ports read as empty Bits at elaboration)
Bits sized(const Bits& b, int n) {
    Bits r(n);
    for (int i = 0; i < n && i < int(b.size()); ++i) r[i] = b[i];
    return r;
}
}  // namespace

RREFInputFIFO::RREFInputFIFO(sc_core::sc_module_name nm, int width, int n_obs,
                             int slot_bits, int clusters, int m, int named, bool bypass)
    : sc_core::sc_module(nm),
      width_(width), n_obs_(n_obs), slot_bits_(slot_bits), clusters_(clusters), m_(m),
      named_(named > 0 ? named : clusters), bypass_enabled_(bypass),
      buf_M_("buf_M", m), buf_s_new_("buf_s_new", m), buf_L_new_("buf_L_new", m),
      buf_c_idx_("buf_c_idx", m), buf_named_("buf_named", m), buf_last_("buf_last", m), buf_slot_("buf_slot", m) {
    SC_METHOD(comb);
    sensitive << push << push_mask << push_syndrome << push_l_bits << push_c_idx << push_named << push_last
              << push_empty_last << push_slot << rd_idx_ << count_ << waiting_;
    for (int i = 0; i < m_; ++i)
        sensitive << buf_M_[i] << buf_s_new_[i] << buf_L_new_[i] << buf_c_idx_[i] << buf_named_[i] << buf_last_[i]
                  << buf_slot_[i];

    SC_METHOD(tick);
    sensitive << clk.pos();
}

RREFInputFIFO::Beat RREFInputFIFO::live_beat() const {
    Beat b;
    b.M = Bits(width_); b.s_new = Bits(width_); b.L_new = Bits(n_obs_); b.c_idx = Bits(clusters_);
    b.named = Bits(named_bits(named_, slot_bits_));
    if (push_empty_last.read() || push.read()) b.slot = push_slot.read();
    if (push_empty_last.read()) {
        const uint32_t g = push_slot.read();
        if (g < uint32_t(clusters_)) { b.c_idx[g] = 1; named_set(b.named, named_ - 1, slot_bits_, g); }
        b.last = true;
    } else if (push.read()) {
        b.M = sized(push_mask.read(), width_);
        const Bits syn = sized(push_syndrome.read(), width_);
        for (int k = 0; k < width_; ++k) b.s_new[k] = b.M[k] & syn[k];
        b.L_new = sized(push_l_bits.read(), n_obs_);
        b.c_idx = sized(push_c_idx.read(), clusters_);
        b.named = sized(push_named.read(), named_bits(named_, slot_bits_));
        b.last = push_last.read();
    }
    return b;
}

bool RREFInputFIFO::bypass() const {
    return bypass_enabled_ &&
           (push.read() || push_empty_last.read()) && count_.read() == 0 && !waiting_.read();
}

bool RREFInputFIFO::send() const {
    return bypass() || (count_.read() > 0 && !waiting_.read());
}

void RREFInputFIFO::comb() {
    const bool v = send();
    Beat b;
    if (!v) {
        b.M = Bits(width_); b.s_new = Bits(width_); b.L_new = Bits(n_obs_); b.c_idx = Bits(clusters_);
        b.named = Bits(named_bits(named_, slot_bits_));
    } else if (bypass()) {
        b = live_beat();
    } else {
        const uint32_t r = rd_idx_.read();
        b.M = buf_M_[r].read(); b.s_new = buf_s_new_[r].read();
        b.L_new = buf_L_new_[r].read(); b.c_idx = buf_c_idx_[r].read(); b.named = buf_named_[r].read();
        b.last = buf_last_[r].read(); b.slot = buf_slot_[r].read();
    }
    valid.write(v);
    last.write(v && b.last);
    M.write(b.M); s_new.write(b.s_new); L_new.write(b.L_new); c_idx.write(b.c_idx); named.write(b.named);
    slot.write(b.slot);
    empty.write(count_.read() == 0);
}

void RREFInputFIFO::tick() {
    if (rst.read() || clear.read()) {
        wr_idx_ = 0; rd_idx_ = 0; count_ = 0; waiting_ = false;
        return;
    }
    const bool     pu = push.read(), pe = push_empty_last.read();
    const uint32_t n  = count_.read();
    const bool     v  = send(), by = bypass();
    const bool     store = (pu || pe) && !by;
    const bool     leave = v && !by;   // a stored entry leaves

    if (pu && pe)                      log_error(name(), "push and push_empty_last in one cycle");
    if (store && !leave && n == uint32_t(m_))
                                       log_error(name(), "push into a full buffer");
    if (update_finish.read() && !waiting_.read())
                                       log_error(name(), "update_finish while not waiting");

    // store the live beat behind the queue
    if (store) {
        const Beat     b = live_beat();
        const uint32_t w = wr_idx_.read();
        buf_M_[w] = b.M; buf_s_new_[w] = b.s_new; buf_L_new_[w] = b.L_new;
        buf_c_idx_[w] = b.c_idx; buf_named_[w] = b.named; buf_last_[w] = b.last; buf_slot_[w] = b.slot;
        wr_idx_ = (w + 1 == uint32_t(m_)) ? 0 : w + 1;
    }
    if (leave) {
        const uint32_t r = rd_idx_.read();
        rd_idx_ = (r + 1 == uint32_t(m_)) ? 0 : r + 1;
    }
    count_ = n + (store ? 1 : 0) - (leave ? 1 : 0);

    // the engine: busy from a sent last beat until update_finish
    const bool sent_last = v && last.read();
    if (update_finish.read()) waiting_ = false;
    if (sent_last)            waiting_ = true;
}

}  // namespace emu
