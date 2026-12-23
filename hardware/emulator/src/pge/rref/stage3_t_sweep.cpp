#include "pge/rref/stage3_t_sweep.hpp"

#include <stdexcept>

#include "log.hpp"

namespace emu {

Stage3TSweep::Stage3TSweep(sc_core::sc_module_name nm, int banks, int depth,
                           int m)
    : sc_core::sc_module(nm),
      in_pivot_bit("in_pivot_bit", m),
      in_pivot_mask("in_pivot_mask", m),
      rd_en("rd_en", banks), rd_addr("rd_addr", banks),
      rd_data("rd_data", banks),
      wr_en("wr_en", banks), wr_addr("wr_addr", banks),
      wr_data("wr_data", banks),
      banks_(banks), depth_(depth), width_(banks * depth), m_(m),
      agen_(banks, depth),
      sweeping_("sweeping"), residual_("residual"),
      pivot_bit_("pivot_bit", m), pivot_mask_("pivot_mask", m) {
    if (m < 1) throw std::invalid_argument("Stage3: m must be >= 1");

    SC_HAS_PROCESS(Stage3TSweep);

    // Combinational: addresses, write data and update_finish within the cycle.
    SC_METHOD(comb);
    sensitive << in_valid << in_any_pivot << in_det_mask_final << residual_ << sweeping_;
    for (int b = 0; b < banks_; ++b) sensitive << rd_data[b];
    for (int j = 0; j < m_; ++j)
        sensitive << in_pivot_bit[j] << in_pivot_mask[j] << pivot_bit_[j] << pivot_mask_[j];

    // Clock only: rst is read as data inside (synchronous reset).
    SC_METHOD(tick);
    sensitive << clk.pos();
    dont_initialize();
}

Bits Stage3TSweep::sweep_source() const {
    if (in_valid.read()) return in_det_mask_final.read();
    const Bits r = residual_.read();
    return r.size() ? r : Bits(width_);
}

Bits Stage3TSweep::pivot_bit_now(int j) const {
    const Bits v = in_valid.read() ? in_pivot_bit[j].read() : pivot_bit_[j].read();
    return static_cast<int>(v.size()) == width_ ? v : Bits(width_);
}

Bits Stage3TSweep::pivot_mask_now(int j) const {
    const Bits v = in_valid.read() ? in_pivot_mask[j].read() : pivot_mask_[j].read();
    return static_cast<int>(v.size()) == width_ ? v : Bits(width_);
}

// on the arrival cycle (the only use): stage 2's flag; checked in tick()
// against the pivot bits themselves
bool Stage3TSweep::any_pivot_now() const {
    return in_any_pivot.read();
}

Bits Stage3TSweep::apply_pivots(const Bits& column) const {
    Bits v = column;
    if (static_cast<int>(v.size()) != width_) v = Bits(width_);
    for (int j = 0; j < m_; ++j) {
        const Bits pb = pivot_bit_now(j);
        bool hit = false;
        for (int i = 0; i < width_ && !hit; ++i)
            if (v[i] && pb[i]) hit = true;
        if (!hit) continue;
        const Bits mask = pivot_mask_now(j);
        for (int i = 0; i < width_; ++i) v[i] ^= mask[i];
    }
    return v;
}

void Stage3TSweep::comb() {
    // This cycle's group: read, update and write within the cycle.
    const bool arriving = in_valid.read();
    const bool active   = arriving ? any_pivot_now() : sweeping_.read();
    const BankAddrs group = agen_.eval(sweep_source());

    for (int b = 0; b < banks_; ++b) {
        const bool en = active && group.en[b];
        rd_en[b].write(en);
        rd_addr[b].write(static_cast<uint32_t>(group.addr[b]));
        wr_en[b].write(en);
        wr_addr[b].write(static_cast<uint32_t>(group.addr[b]));
        wr_data[b].write(en ? apply_pivots(rd_data[b].read()) : Bits(width_));
    }

    // The last write data is presented now: no pivots on arrival, or the last
    // group of a sweep.
    const bool nothing_to_sweep = arriving && !any_pivot_now();
    const bool last_group       = active && !group.next_mask.any();
    update_finish.write(nothing_to_sweep || last_group);
}

void Stage3TSweep::tick() {
    if (rst.read()) {
        sweeping_.write(false);
        residual_.write(Bits(width_));
        for (int j = 0; j < m_; ++j) {
            pivot_bit_[j].write(Bits(width_));
            pivot_mask_[j].write(Bits(width_));
        }
        return;
    }

    const BankAddrs group = agen_.eval(sweep_source());

    // The mask handed over early: the RTL's first group comes from it.
    if (pre_valid.read()) {
        if (in_valid.read() || sweeping_.read())
            log_error(name(), "pre_valid during a sweep");
        pre_mask_ = pre_det_mask.read();
        pre_seen_ = true;
    }
    if (in_valid.read()) {
        bool any = false;
        for (int j = 0; j < m_; ++j) if (in_pivot_bit[j].read().any()) any = true;
        if (any && (!pre_seen_ || !(pre_mask_ == in_det_mask_final.read())))
            log_error(name(), "the mask handed over early differs from in_det_mask_final");
    }

    if (in_valid.read()) {
        // A transaction arriving now latches its pivots; comb() did group 0.
        bool any_pivot = false;
        for (int j = 0; j < m_; ++j) {
            const Bits pb = in_pivot_bit[j].read();
            pivot_bit_[j].write(pb);
            pivot_mask_[j].write(in_pivot_mask[j].read());
            if (pb.any()) any_pivot = true;
        }
        if (any_pivot != in_any_pivot.read())
            log_error(name(), "in_any_pivot disagrees with the pivot bits");
        residual_.write(any_pivot ? group.next_mask : Bits(width_));
        sweeping_.write(any_pivot && group.next_mask.any());
        return;
    }

    if (sweeping_.read()) {
        residual_.write(group.next_mask);
        sweeping_.write(group.next_mask.any());
    }
}

}  // namespace emu
