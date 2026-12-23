#include "pge/bank_candidate.hpp"

#include <stdexcept>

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
    for (int i = 0; i < width && i < 32; ++i) b[i] = (v >> i) & 1;
    return b;
}

std::vector<Bits> words_from(const std::vector<uint32_t>& vs, int width) {
    std::vector<Bits> out;
    out.reserve(vs.size());
    for (uint32_t v : vs) out.push_back(from_u32(v, width));
    return out;
}

int bits_for(int n) {           // bits to index n values, at least 1
    int b = 0;
    while ((1 << b) < n) ++b;
    return b < 1 ? 1 : b;
}

}  // namespace

BankCandidate::BankCandidate(sc_core::sc_module_name nm, int depth, int dmax,
                             int entries, int fid_bits, int weight_bits,
                             int vw_bits)
    : sc_core::sc_module(nm),
      depth_(depth), dmax_(dmax), entries_(entries), fid_bits_(fid_bits),
      weight_bits_(weight_bits), vw_bits_(vw_bits),
      weight_inf_((1u << weight_bits) - 1u),
      vw_inf_((1u << vw_bits) - 1u),
      vw_max_finite_((1u << vw_bits) - 2u),
      base_("base", depth, bits_for(entries)),
      dp_cache_("dp_cache", depth, vw_bits, 1),
      fault_store_("fault_store", entries, fid_bits),
      weight_store_("weight_store", entries, weight_bits) {
    if (vw_bits < weight_bits)
        throw std::invalid_argument("BankCandidate: vw_bits must be >= weight_bits");
    if (weight_bits > 31 || vw_bits > 31)
        throw std::invalid_argument("BankCandidate: widths above 31 bits unsupported");

    // base: asynchronous read at the incoming offset
    base_.addr(in_offset);
    base_.data(base_data_);

    // dp cache: port A at the incoming offset; port B unused (tied)
    dp_cache_.clk(clk);
    dp_cache_.wr_en(cache_wr_en_);
    dp_cache_.wr_addr(in_offset);
    dp_cache_.wr_data(cache_wr_data_);
    dp_cache_.rd_data_a(cache_rd_data_);
    dp_cache_.rd_addr_b(cache_addr_b_);
    dp_cache_.rd_data_b(cache_rd_data_b_);

    // the two stores share one address and enable
    fault_store_.clk(clk);
    fault_store_.en(store_en_);
    fault_store_.addr(store_addr_);
    fault_store_.data(fault_data_);
    fault_store_.data_valid(fault_valid_);

    weight_store_.clk(clk);
    weight_store_.en(store_en_);
    weight_store_.addr(store_addr_);
    weight_store_.data(weight_data_);
    weight_store_.data_valid(weight_valid_);

    SC_METHOD(issue);
    sensitive << in_valid << in_offset << use_cache << available_word
              << excluded_word << base_data_ << dp_word << cache_rd_data_;

    SC_METHOD(tick);
    sensitive << clk.pos();     // clock only; rst read as data inside
}

// ------------------------------------------------------------------ arith --
uint32_t BankCandidate::weight_to_vw(uint32_t w) const {
    return w >= weight_inf_ ? vw_inf_ : w;
}

uint32_t BankCandidate::vw_add(uint32_t a, uint32_t b) const {
    if (a == vw_inf_ || b == vw_inf_) return vw_inf_;
    const uint64_t s = uint64_t(a) + uint64_t(b);
    return s > vw_max_finite_ ? vw_max_finite_ : uint32_t(s);
}

// ---------------------------------------------------------------- cycle 0 --
void BankCandidate::issue() {
    const uint32_t off = in_offset.read();
    rd_offset.write(off);

    // Fill the cache from the real dp while use_cache is low.
    cache_wr_en_.write(in_valid.read() && !use_cache.read());
    cache_wr_data_.write(from_u32(dp_word.read(), vw_bits_));

    // eligible = available & ~excluded; lowest set bit -> position.
    const Bits& av = available_word.read();
    const Bits& ex = excluded_word.read();
    int p = -1;
    if (in_valid.read()) {
        for (int i = 0; i < dmax_; ++i) {
            const bool a = i < int(av.size()) && av[i];
            const bool e = i < int(ex.size()) && ex[i];
            if (a && !e) { p = i; break; }
        }
    }

    if (p >= 0) {
        store_en_.write(true);
        store_addr_.write(to_u32(base_data_.read()) + uint32_t(p));
    } else {
        store_en_.write(false);
        store_addr_.write(0);
    }
}

// ---------------------------------------------------------------- clocked --
void BankCandidate::tick() {
    if (rst.read()) {
        p_valid_.write(false);
        p_dp_.write(0);
        p_last_.write(false);
        cand_valid.write(false);
        cand_vw.write(0);
        cand_fault.write(0);
        out_last.write(false);
        return;
    }

    // Cycle 1 -> outputs: the store data of last edge's read plus the captured dp.
    const bool v = p_valid_.read();
    cand_valid.write(v);
    cand_vw.write(v ? vw_add(p_dp_.read(), weight_to_vw(to_u32(weight_data_.read()))) : 0);
    cand_fault.write(v ? to_u32(fault_data_.read()) : 0);
    out_last.write(p_last_.read());

    // Cycle 0 -> pipeline register: read issued, the dp to add, the marker.
    p_valid_.write(store_en_.read());
    p_dp_.write(use_cache.read() ? to_u32(cache_rd_data_.read()) : dp_word.read());
    p_last_.write(in_last.read());
}

// ------------------------------------------------------------------- init --
void BankCandidate::load_base(const std::vector<uint32_t>& base) {
    base_.load(words_from(base, bits_for(entries_)));
}

void BankCandidate::load_entries(const std::vector<uint32_t>& fault_ids,
                                 const std::vector<uint32_t>& weights) {
    if (fault_ids.size() != weights.size())
        throw std::invalid_argument("BankCandidate: store lengths differ");
    fault_store_.load(words_from(fault_ids, fid_bits_));
    weight_store_.load(words_from(weights, weight_bits_));
}

void BankCandidate::load_mem_files(const std::string& base_path,
                                   const std::string& fault_path,
                                   const std::string& weight_path,
                                   const std::string& fmt) {
    base_.load_mem_file(base_path, fmt);
    fault_store_.load_mem_file(fault_path, fmt);
    weight_store_.load_mem_file(weight_path, fmt);
}

uint32_t BankCandidate::debug_cache(uint32_t offset) const {
    return to_u32(dp_cache_.peek(offset));
}

}  // namespace emu
