#include "pge/exclusion_list.hpp"

#include <stdexcept>

#include "log.hpp"

namespace emu {

ExclusionList::ExclusionList(sc_core::sc_module_name nm, int depth, int dmax,
                             int max_entries)
    : sc_core::sc_module(nm),
      depth_(depth), dmax_(dmax), max_entries_(max_entries),
      valid_("valid", max_entries), offset_("offset", max_entries),
      onehot_("onehot", max_entries) {
    if (max_entries < 1)
        throw std::invalid_argument("ExclusionList: max_entries must be >= 1");

    SC_METHOD(query);
    sensitive << q_offset << add_valid << add_offset << add_position;
    for (int i = 0; i < max_entries_; ++i)
        sensitive << valid_[i] << offset_[i] << onehot_[i];

    SC_METHOD(tick);
    sensitive << clk.pos();     // clock only; rst read as data inside
}

void ExclusionList::query() {
    Bits out(dmax_);
    const uint32_t q = q_offset.read();
    for (int i = 0; i < max_entries_; ++i) {
        if (!valid_[i].read() || offset_[i].read() != q) continue;
        const Bits& oh = onehot_[i].read();
        for (int k = 0; k < dmax_; ++k) out[k] |= oh[k];
    }
    // bypass: the entry being added this cycle
    if (add_valid.read() && add_offset.read() == q) {
        const uint32_t p = add_position.read();
        if (p < uint32_t(dmax_)) out[p] = 1;
    }
    excluded_word.write(out);
}

void ExclusionList::tick() {
    if (rst.read() || step_start.read()) {
        for (int i = 0; i < max_entries_; ++i) valid_[i].write(false);
        count_.write(0);
        full.write(false);
        return;
    }
    if (!add_valid.read()) return;

    const int n = count_.read();
    if (n >= max_entries_) {
        log_error(name(), "add beyond max_entries");
        return;
    }
    const uint32_t p = add_position.read();
    if (p >= uint32_t(dmax_)) log_error(name(), "add_position beyond dmax");
    if (add_offset.read() >= uint32_t(depth_)) log_error(name(), "add_offset beyond depth");

    Bits oh(dmax_);
    if (p < uint32_t(dmax_)) oh[p] = 1;
    valid_[n].write(true);
    offset_[n].write(add_offset.read());
    onehot_[n].write(oh);
    count_.write(n + 1);
    full.write(n + 1 >= max_entries_);
}

}  // namespace emu
