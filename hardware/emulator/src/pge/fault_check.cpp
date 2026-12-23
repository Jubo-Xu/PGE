// fault_check.cpp - see fault_check.hpp.
#include "pge/fault_check.hpp"

#include <string>

#include "log.hpp"

namespace emu {

FaultCheck::FaultCheck(sc_core::sc_module_name nm, int banks /* owner entries */, int slot_bits,
                       int clusters, int n_obs, int round_bits)
    : sc_core::sc_module(nm),
      owner_valid("owner_valid", banks),
      owner_slot("owner_slot", banks),
      paused("paused", clusters),
      unpause_round("unpause_round", clusters),
      banks_(banks), slot_bits_(slot_bits), clusters_(clusters),
      n_obs_(n_obs), round_bits_(round_bits) {
    SC_METHOD(comb);
    sensitive << winner_valid << winner_found << winner_info << slot << current_round;
    for (int b = 0; b < banks_; ++b) sensitive << owner_valid[b] << owner_slot[b];
    for (int c = 0; c < clusters_; ++c) sensitive << paused[c] << unpause_round[c];
}

void FaultCheck::comb() {
    Bits     part(clusters_), cidx(clusters_), l(n_obs_);
    Bits     list(named_bits(banks_ + 1, slot_bits_));
    bool     fut = false, abs = false, pv = false;
    uint32_t pr = 0;

    if (winner_valid.read() && winner_found.read()) {
        const Bits&    info  = winner_info.read();
        const uint32_t ready = extract(info, n_obs_, round_bits_);
        const uint32_t g     = slot.read();

        fut = ready > current_round.read();
        abs = !fut;

        if (fut) {
            pv = true;
            pr = ready;
        } else {
            for (int k = 0; k < n_obs_; ++k) l[k] = info[k];
            for (int b = 0; b < banks_; ++b) {
                if (!owner_valid[b].read()) continue;
                const uint32_t o = owner_slot[b].read();
                if (o >= uint32_t(clusters_)) {
                    log_error(name(), "owner_slot out of range on bank " + std::to_string(b));
                    continue;
                }
                if (o != g) { part[o] = 1; named_set(list, b, slot_bits_, o); }
            }
            cidx = part;
            cidx[g] = 1;
            named_set(list, banks_, slot_bits_, g);
            for (int c = 0; c < clusters_; ++c) {
                if (part[c] && paused[c].read()) {
                    pv = true;
                    if (unpause_round[c].read() > pr) pr = unpause_round[c].read();
                }
            }
        }
    }

    future.write(fut);
    absorb.write(abs);
    partners.write(part);
    c_idx.write(cidx);
    named.write(list);
    l_bits.write(l);
    pause_valid.write(pv);
    pause_round.write(pr);
}

}  // namespace emu
