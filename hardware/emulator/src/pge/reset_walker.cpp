#include "pge/reset_walker.hpp"

#include "log.hpp"

namespace emu {

ResetWalker::ResetWalker(sc_core::sc_module_name nm, int depth)
    : sc_core::sc_module(nm), depth_(depth) {
    SC_METHOD(comb);
    sensitive << start << walking_ << next_;

    SC_METHOD(tick);
    sensitive << clk.pos();     // clock only; rst read as data inside
}

void ResetWalker::comb() {
    const bool st  = start.read();
    const bool act = walking_.read();

    // The offset written this cycle: 0 on a start, else the counter.
    const uint32_t offset = st ? 0u : next_.read();
    const bool writing = st || act;

    wr_valid.write(writing);
    wr_offset.write(writing ? offset : 0u);
    busy.write(writing);
    done.write(writing && int(offset) == depth_ - 1);
}

void ResetWalker::tick() {
    if (rst.read()) {
        // Reset starts a walk: out of reset at offset 0, the counter continues.
        walking_.write(true);
        next_.write(0);
        return;
    }
    if (start.read() && walking_.read())
        log_error(name(), "start while a walk is in progress");

    if (start.read()) {
        // Offset 0 is written this cycle; the counter takes over from 1.
        walking_.write(depth_ > 1);
        next_.write(1);
    } else if (walking_.read()) {
        const uint32_t offset = next_.read();
        walking_.write(int(offset) < depth_ - 1);
        next_.write(offset + 1);
    }
}

}  // namespace emu
