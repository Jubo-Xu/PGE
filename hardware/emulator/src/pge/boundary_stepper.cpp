#include "pge/boundary_stepper.hpp"

#include "log.hpp"

namespace emu {

BoundaryStepper::BoundaryStepper(sc_core::sc_module_name nm, int banks, int depth)
    : sc_core::sc_module(nm),
      issue_offset("issue_offset", banks),
      gen_(banks, depth) {
    SC_METHOD(comb);
    sensitive << sweep_start << boundary_mask << remaining_ << active_;

    SC_METHOD(tick);
    sensitive << clk.pos();     // clock only; rst read as data inside
}

void BoundaryStepper::comb() {
    const bool start = sweep_start.read();
    const bool act   = active_.read();

    // The mask walked this cycle: the new boundary on a start, else what is
    // left of the current sweep.  Nothing when idle.
    Bits mask(gen_.width());
    if (start)    mask = boundary_mask.read();
    else if (act) mask = remaining_.read();

    BankAddrs a = gen_.eval(mask);

    const bool walking = start || act;
    issue_valid.write(walking ? a.en : Bits(gen_.banks()));
    for (int b = 0; b < gen_.banks(); ++b)
        issue_offset[b].write(walking && a.en[b] ? uint32_t(a.addr[b]) : 0u);

    // This cycle issues the final checks iff nothing remains after it.
    const bool last = walking && !a.next_mask.any();
    last_issue.write(last);
    busy.write(walking);

    next_remaining_.write(a.next_mask);
    last_now_.write(last);
}

void BoundaryStepper::tick() {
    if (rst.read()) {
        remaining_.write(Bits(gen_.width()));
        active_.write(false);
        return;
    }
    if (sweep_start.read() && active_.read())
        log_error(name(), "sweep_start while a sweep is in progress");

    if (sweep_start.read() || active_.read()) {
        remaining_.write(next_remaining_.read());
        // Still active next cycle unless this cycle issued the last checks.
        active_.write(!last_now_.read());
    }
}

}  // namespace emu
