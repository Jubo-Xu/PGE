#include "pge/check_tables.hpp"

#include "log.hpp"

namespace emu {

namespace {

uint32_t to_u32(const Bits& b) {
    uint32_t v = 0;
    for (std::size_t i = 0; i < b.size() && i < 32; ++i)
        if (b[i]) v |= (1u << i);
    return v;
}

Bits from_u32(uint32_t v, int width) {
    Bits b(width);
    for (int i = 0; i < width; ++i) b[i] = (v >> i) & 1u;
    return b;
}

}  // namespace

CheckTables::CheckTables(sc_core::sc_module_name nm, int depth, int dmax,
                         int vw_bits, int slot_bits)
    : sc_core::sc_module(nm),
      depth_(depth), dmax_(dmax), vw_bits_(vw_bits), slot_bits_(slot_bits),
      available_("available", depth, dmax, 2),
      dp_("dp", depth, vw_bits, 2),
      owner_("owner", depth, slot_bits, 2),
      image_("image", depth, dmax) {
    available_.clk(clk);
    available_.wr_en(avail_wr_en_);
    available_.wr_addr(wr_addr_);
    available_.wr_data(avail_wr_data_);
    available_.rd_data_a(avail_old_);
    available_.rd_addr_b(rd_offset);
    available_.rd_data_b(avail_rd_b_);

    dp_.clk(clk);
    dp_.wr_en(dp_wr_en_);
    dp_.wr_addr(wr_addr_);
    dp_.wr_data(dp_wr_data_);
    dp_.rd_data_a(dp_old_);
    dp_.rd_addr_b(rd_offset);
    dp_.rd_data_b(dp_rd_b_);

    owner_.clk(clk);
    owner_.wr_en(owner_wr_en_);
    owner_.wr_addr(wr_addr_);
    owner_.wr_data(owner_wr_data_);
    owner_.rd_data_a(owner_old_);
    owner_.rd_addr_b(owner_offset);
    owner_.rd_data_b(owner_rd_b_);

    image_.addr(walk_offset);
    image_.data(image_data_);

    SC_METHOD(comb);
    sensitive << upd_valid << upd_offset << upd_position << upd_vw << upd_slot
              << seed_valid << seed_offset << seed_slot
              << walk_valid << walk_offset
              << avail_old_ << dp_old_ << image_data_
              << avail_rd_b_ << dp_rd_b_ << owner_rd_b_;

    SC_METHOD(check);
    sensitive << clk.pos();
}

void CheckTables::comb() {
    const bool walk = walk_valid.read();
    const bool upd  = upd_valid.read();
    const bool seed = seed_valid.read();

    // One write address for the three tables; the read-back follows it.
    const uint32_t addr = walk ? walk_offset.read()
                        : upd  ? upd_offset.read()
                        : seed ? seed_offset.read() : 0u;
    wr_addr_.write(addr);

    // available: image on a walk, one bit cleared on an update
    Bits avail_new = avail_old_.read();
    if (avail_new.size() != std::size_t(dmax_)) avail_new = Bits(dmax_);
    if (upd && upd_position.read() < uint32_t(dmax_)) avail_new[upd_position.read()] = 0;
    avail_wr_en_.write(walk || upd);
    avail_wr_data_.write(walk ? image_data_.read() : avail_new);
    upd_still_available.write(upd && avail_new.any());

    // dp: infinity on a walk, zero on a seed, min on an update
    const uint32_t inf    = (vw_bits_ >= 32) ? 0xFFFFFFFFu : ((1u << vw_bits_) - 1u);
    const uint32_t dp_old = to_u32(dp_old_.read());
    const uint32_t dp_new = walk ? inf
                          : seed ? 0u
                          : (upd_vw.read() < dp_old ? upd_vw.read() : dp_old);
    dp_wr_en_.write(walk || upd || seed);
    dp_wr_data_.write(from_u32(dp_new, vw_bits_));

    // owner: cleared on a walk, the slot otherwise
    const uint32_t owner_new = walk ? 0u : upd ? upd_slot.read() : seed_slot.read();
    owner_wr_en_.write(walk || upd || seed);
    owner_wr_data_.write(from_u32(owner_new, slot_bits_));

    // reads
    const Bits& a = avail_rd_b_.read();
    available_word.write(a.size() == std::size_t(dmax_) ? a : Bits(dmax_));
    dp_word.write(to_u32(dp_rd_b_.read()));
    owner_slot.write(to_u32(owner_rd_b_.read()));
}

void CheckTables::check() {
    const int n = int(walk_valid.read()) + int(upd_valid.read()) + int(seed_valid.read());
    if (n > 1)
        log_error(name(), "walk, update and seed must not be valid in the same cycle");
    if (upd_valid.read() && upd_position.read() >= uint32_t(dmax_))
        log_error(name(), "update position out of range");
}

void CheckTables::load_image(const std::vector<Bits>& words) { image_.load(words); }

void CheckTables::load_image_mem_file(const std::string& path, const std::string& fmt) {
    image_.load_mem_file(path, fmt);
}

uint32_t CheckTables::peek_dp(uint32_t o) const    { return to_u32(dp_.peek(o)); }
uint32_t CheckTables::peek_owner(uint32_t o) const { return to_u32(owner_.peek(o)); }

}  // namespace emu
