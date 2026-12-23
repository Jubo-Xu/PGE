#include "pge/grow_tables.hpp"

#include <stdexcept>

#include "log.hpp"

namespace emu {

namespace {

Bits sized(const Bits& b, int width) {   // size-guard a signal that may not be driven yet
    return b.size() == std::size_t(width) ? b : Bits(width);
}

int log2_exact(int n) {
    int k = 0;
    while ((1 << k) < n) ++k;
    if ((1 << k) != n) throw std::invalid_argument("GrowTables: banks must be a power of two");
    return k;
}

}  // namespace

GrowTables::GrowTables(sc_core::sc_module_name nm, int width, int banks, int dmax,
                       int vw_bits, int slot_bits, int clusters, int checks_per_fault,
                       int index_bits, int pos_bits)
    : sc_core::sc_module(nm),
      rd_offset("rd_offset", banks), available_word("available_word", banks),
      dp_word("dp_word", banks),
      owner_valid("owner_valid", checks_per_fault), owner_slot("owner_slot", checks_per_fault),
      width_(width), banks_(banks), depth_(width / banks), dmax_(dmax),
      vw_bits_(vw_bits), slot_bits_(slot_bits), clusters_(clusters),
      checks_per_fault_(checks_per_fault), index_bits_(index_bits), pos_bits_(pos_bits),
      bank_("bank"),
      walker_("walker", width / banks),
      has_available_image_("has_available_image", 1, width),
      check_slot_("check_slot", width),
      merged_into_("merged_into", clusters),
      bank_owner_offset_("bank_owner_offset", banks), bank_owner_slot_("bank_owner_slot", banks),
      bank_upd_valid_("bank_upd_valid", banks), bank_still_available_("bank_still_available", banks),
      bank_upd_offset_("bank_upd_offset", banks), bank_upd_position_("bank_upd_position", banks),
      bank_upd_vw_("bank_upd_vw", banks), bank_upd_slot_("bank_upd_slot", banks),
      bank_seed_valid_("bank_seed_valid", banks),
      bank_seed_offset_("bank_seed_offset", banks), bank_seed_slot_("bank_seed_slot", banks) {
    if (width % banks != 0) throw std::invalid_argument("GrowTables: width must be a multiple of banks");
    log2_exact(banks);   // bank = index mod banks must be a bit field

    bank_.init(banks, [&](const char* n, std::size_t) {
        return new CheckTables(n, depth_, dmax, vw_bits, slot_bits);
    });
    for (int b = 0; b < banks_; ++b) {
        CheckTables& t = bank_[b];
        t.clk(clk);
        t.rd_offset(rd_offset[b]);
        t.available_word(available_word[b]);
        t.dp_word(dp_word[b]);
        t.owner_offset(bank_owner_offset_[b]);
        t.owner_slot(bank_owner_slot_[b]);
        t.upd_valid(bank_upd_valid_[b]);
        t.upd_offset(bank_upd_offset_[b]);
        t.upd_position(bank_upd_position_[b]);
        t.upd_vw(bank_upd_vw_[b]);
        t.upd_slot(bank_upd_slot_[b]);
        t.upd_still_available(bank_still_available_[b]);
        t.seed_valid(bank_seed_valid_[b]);
        t.seed_offset(bank_seed_offset_[b]);
        t.seed_slot(bank_seed_slot_[b]);
        t.walk_valid(walk_valid_);
        t.walk_offset(walk_offset_);
    }

    // the walker: rst resets it into a walk, shot_reset starts one
    walker_.clk(clk);
    walker_.rst(rst);
    walker_.start(shot_reset);
    walker_.wr_valid(walk_valid_);
    walker_.wr_offset(walk_offset_);
    walker_.busy(walk_busy);
    walker_.done(walk_done_);

    has_available_image_.addr(image_addr_);   // stays 0: a one-word ROM
    has_available_image_.data(image_word_);

    SC_METHOD(comb);
    sensitive << slot << seed_valid << seed_check << seed_slot
              << winner_checks << winner_positions
              << u_valid_ << u_checks_ << u_positions_ << u_vw_ << u_slot_
              << has_available_ << owned_checks_;
    for (int c = 0; c < clusters_; ++c) sensitive << merged_into_[c];
    for (int k = 0; k < width_; ++k) sensitive << check_slot_[k];
    for (int b = 0; b < banks_; ++b) sensitive << bank_owner_slot_[b];

    SC_METHOD(tick);
    sensitive << clk.pos();
}

// One fault word -> per-bank has_check / offset / position, and the W-bit mask.
// report = log protocol violations (from the clocked check only).
GrowTables::Split GrowTables::split(const Bits& checks, const Bits& positions,
                                    bool report) const {
    Split s;
    s.has_check.assign(banks_, false);
    s.offset.assign(banks_, 0u);
    s.position.assign(banks_, 0u);
    s.mask = Bits(width_);
    s.entry_bank.assign(checks_per_fault_, -1);
    const std::size_t entry_bits = 1 + std::size_t(index_bits_);
    for (int i = 0; i < checks_per_fault_; ++i) {
        const std::size_t base = std::size_t(i) * entry_bits;
        if (base >= checks.size() || !checks[base]) continue;          // valid bit
        const uint32_t index = extract(checks, base + 1, index_bits_);
        if (index >= uint32_t(width_)) {
            if (report) log_error(name(), "fault word entry out of range");
            continue;
        }
        const uint32_t b = index % banks_, o = index / banks_;
        if (s.has_check[b]) {
            if (report) log_error(name(), "two fault word entries in one bank");
            continue;
        }
        s.has_check[b] = true;
        s.entry_bank[i] = int(b);
        s.offset[b]    = o;
        s.position[b]  = extract(positions, std::size_t(i) * pos_bits_, pos_bits_);
        s.mask[index]  = 1;
    }
    return s;
}

// The row of slot c: every owned check whose slot number is c.
Bits GrowTables::row_of(uint32_t c) const {
    Bits row(width_);
    if (c >= uint32_t(clusters_)) return row;
    const Bits owned = sized(owned_checks_.read(), width_);
    for (int k = 0; k < width_; ++k)
        if (owned[k] && check_slot_[k].read() == c) row[k] = 1;
    return row;
}

void GrowTables::comb() {
    const Bits owned = sized(owned_checks_.read(), width_);

    // --- lookup on the live words ---
    const Split live = split(winner_checks.read(), winner_positions.read(), false);
    for (int b = 0; b < banks_; ++b) bank_owner_offset_[b].write(live.offset[b]);
    for (int i = 0; i < checks_per_fault_; ++i) {        // one answer per fault-word entry
        // the live slot of the entry's check (owner RAM + merged_into agree, checked in tick)
        const int b = live.entry_bank[i];
        bool      valid = false;
        uint32_t  live_slot = 0;
        if (b >= 0) {
            const uint32_t k = live.offset[b] * banks_ + b;
            valid     = owned[k];
            live_slot = check_slot_[k].read();
        }
        owner_valid[i].write(valid);
        owner_slot[i].write(valid ? live_slot : 0u);
    }
    winner_mask.write(live.mask);

    // --- bank commands: seed from the live inputs, update from the update register ---
    const Split    upd    = split(u_checks_.read(), u_positions_.read(), false);
    const bool     seed   = seed_valid.read();
    const uint32_t seed_b = seed_check.read() % banks_;
    const uint32_t seed_o = seed_check.read() / banks_;
    for (int b = 0; b < banks_; ++b) {
        bank_seed_valid_[b].write(seed && seed_b == uint32_t(b));
        bank_seed_offset_[b].write(seed_o);
        bank_seed_slot_[b].write(seed_slot.read());

        bank_upd_valid_[b].write(u_valid_.read() && upd.has_check[b]);
        bank_upd_offset_[b].write(upd.offset[b]);
        bank_upd_position_[b].write(upd.position[b]);
        bank_upd_vw_[b].write(u_vw_.read());
        bank_upd_slot_[b].write(u_slot_.read());
    }

    // --- reads ---
    const uint32_t s = slot.read();
    cluster_row.write(row_of(s));
    has_available.write(sized(has_available_.read(), width_));
    owned_checks.write(owned);
}

void GrowTables::tick() {
    const bool seed       = seed_valid.read();
    const bool upd        = upd_valid.read();
    const bool pending    = u_valid_.read();          // an update captured last cycle
    const bool walk_first = walk_valid_.read() && walk_offset_.read() == 0u;

    // --- protocol checks ---
    if ((seed || upd) && walk_busy.read())
        log_error(name(), "seed or update during the walk");
    if (seed && upd)
        log_error(name(), "seed and update in the same cycle");
    if (upd && pending)
        log_error(name(), "update in the cycle after an update");
    if (seed && pending)
        log_error(name(), "seed in the cycle after an update");
    if (upd) split(winner_checks.read(), winner_positions.read(), true);
    {   // the lookup through check_slot against the owner RAM via merged_into
        const Split live = split(winner_checks.read(), winner_positions.read(), false);
        const Bits  owned = sized(owned_checks_.read(), width_);
        for (int i = 0; i < checks_per_fault_; ++i) {
            const int b = live.entry_bank[i];
            if (b < 0) continue;
            const uint32_t k = live.offset[b] * banks_ + b;
            if (!owned[k]) continue;
            const uint32_t stored = bank_owner_slot_[b].read();
            const uint32_t via = stored < uint32_t(clusters_) ? merged_into_[stored].read() : ~0u;
            if (via != check_slot_[k].read())
                log_error(name(), "lookup: check_slot differs from the owner RAM via merged_into");
        }
    }
    if (seed && seed_check.read() >= uint32_t(width_))
        log_error(name(), "seed check out of range");
    if (seed && seed_slot.read() >= uint32_t(clusters_))
        log_error(name(), "seed slot out of range");

    // --- rst, or the first walk cycle: the registers take their shot values
    // (rst clears has_available; the walk loads the image one cycle later, as in the RTL) ---
    if (rst.read() || walk_first) {
        has_available_.write(rst.read() ? Bits(width_) : sized(image_word_.read(), width_));
        owned_checks_.write(Bits(width_));
        for (int c = 0; c < clusters_; ++c) merged_into_[c].write(uint32_t(c));
        u_valid_.write(false);
        return;
    }

    Bits ha = sized(has_available_.read(), width_);
    Bits oc = sized(owned_checks_.read(), width_);

    // --- apply the captured update (cycle T+1); the banks write theirs now too ---
    if (pending) {
        const Split    u = split(u_checks_.read(), u_positions_.read(), false);
        const uint32_t s = u_slot_.read();
        const int  np    = checks_per_fault_ + 1;
        const Bits named = sized(u_named_.read(), named_bits(np, slot_bits_));
        for (int k = 0; k < width_; ++k) {               // merge = relabel the partners' checks
            const uint32_t o = check_slot_[k].read();
            if (oc[k] && named_has(named, np, slot_bits_, o)) check_slot_[k].write(s);
        }
        for (int b = 0; b < banks_; ++b) {               // the fault's own checks
            if (!u.has_check[b]) continue;
            const uint32_t k = u.offset[b] * banks_ + b;
            ha[k] = bank_still_available_[b].read();     // the bank's new available word != 0
            oc[k] = 1;
            check_slot_[k].write(s);
        }
        for (int c = 0; c < clusters_; ++c) {
            const uint32_t m = merged_into_[c].read();
            if (named_has(named, np, slot_bits_, m)) merged_into_[c].write(s);
        }
        has_available_.write(ha);
        owned_checks_.write(oc);
    }

    // --- seed (cycle S) ---
    if (seed) {
        const uint32_t k = seed_check.read();
        if (k < uint32_t(width_)) {
            oc[k] = 1;
            check_slot_[k].write(seed_slot.read());
        }
        owned_checks_.write(oc);
    }

    // --- capture the update (cycle T) ---
    u_valid_.write(upd);
    if (upd) {
        u_checks_.write(winner_checks.read());
        u_positions_.write(winner_positions.read());
        u_vw_.write(upd_vw.read());
        u_named_.write(upd_named.read());
        u_slot_.write(slot.read());
    }
}

void GrowTables::load_bank_image(int b, const std::vector<Bits>& words) {
    bank_[b].load_image(words);
}
void GrowTables::load_bank_image_mem_file(int b, const std::string& path, const std::string& fmt) {
    bank_[b].load_image_mem_file(path, fmt);
}
void GrowTables::load_has_available_image(const Bits& word) {
    has_available_image_.load(std::vector<Bits>{word});
}
void GrowTables::load_has_available_image_mem_file(const std::string& path, const std::string& fmt) {
    has_available_image_.load_mem_file(path, fmt);
}

}  // namespace emu
