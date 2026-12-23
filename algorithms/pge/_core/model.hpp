// model.hpp - static description of a decoding problem: the parsed DEM (faults,
// flips, weights), the detectors' rounds and the derived tables (adjacency rows
// sorted by growth weight, entry positions, ready rounds, detectors by round),
// all as flat CSR arrays.
//
// Definitions follow pge_jit/parity_matrix_construct_jit.py and the
// ClusteringJITHardware constructor (round = rank of the integer time
// coordinate, sentinel -10 and missing coordinates -> round 0; weight =
// log((1 - p) / p) nats); pge/tests compare every table against them.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "quant.hpp"

namespace pge {

struct Model {
    Quant quant;
    bool decomposed = false;            // true: split at ^ separators
    std::string cluster_weights = "real";  // growth weights: "real" or "ones"

    int32_t n_det = 0;
    int32_t n_obs = 0;
    int32_t n_faults = 0;
    int32_t total_rounds = 0;

    // Per detector.
    std::vector<int32_t> time_round;

    // Per fault.
    std::vector<int32_t> fault_det_ptr;   // CSR into fault_det, size n_faults + 1
    std::vector<int32_t> fault_det;       // detector ids, ascending within a fault
    std::vector<uint64_t> obs_mask;       // bit l = fault flips observable l (n_obs <= 64)
    std::vector<double> prob;
    std::vector<double> weight_raw;       // log((1-p)/p), +inf outside (0,1)
    std::vector<int64_t> weight_gap_q;    // fixed mode: quantised weight (weight domain)
    std::vector<double> vw_key;           // growth weight in the vw domain, as the sort key
    std::vector<int32_t> ready_round;

    // Per detector: faults sorted by (vw_key, fault id).
    std::vector<int32_t> check_fault_ptr;  // size n_det + 1
    std::vector<int32_t> check_fault;

    // Per fault: (detector, position in that detector's row) pairs, in
    // ascending detector order.
    std::vector<int32_t> entry_ptr;        // size n_faults + 1
    std::vector<int32_t> entry_check;
    std::vector<int32_t> entry_pos;

    // Detectors by round, in index order within a round.
    std::vector<int32_t> round_det_ptr;    // size total_rounds + 1
    std::vector<int32_t> round_det;

    // Round word of round r (what Engine::feed_round takes): bit i (byte i/8,
    // bit i%8) = detector round_det[round_det_ptr[r] + i].
    int32_t round_word_bytes(int r) const {
        return (round_det_ptr[r + 1] - round_det_ptr[r] + 7) / 8;
    }
    // Gather round r's word from a bit-packed shot into `word` (round_word_bytes(r) bytes).
    void round_word(const uint8_t* packed, int r, uint8_t* word) const {
        const int32_t p0 = round_det_ptr[r], p1 = round_det_ptr[r + 1];
        std::memset(word, 0, size_t(round_word_bytes(r)));
        for (int32_t p = p0; p < p1; ++p) {
            const int32_t d = round_det[p];
            if ((packed[d >> 3] >> (d & 7)) & 1) word[(p - p0) >> 3] |= uint8_t(1u << ((p - p0) & 7));
        }
    }

    // Shape statistics.
    int32_t max_check_degree = 0;   // longest adjacency row
    int32_t max_fault_degree = 0;   // most detectors in one fault
    int32_t n_boundary = 0;         // faults with <= 1 detector
    int32_t n_timelike = 0;         // > 1 detector, more than one distinct time coordinate
    int32_t n_spacelike = 0;        // > 1 detector, one time coordinate
    int32_t n_logical_check_nodes = 0;  // detectors with the sentinel time coordinate

    // Parse a flattened stim DEM (text) and build every table; invalid_argument
    // on repeat blocks, malformed lines, > 64 observables, bad cluster_weights.
    static Model from_dem_text(const std::string& text, const Quant& quant,
                               bool decompose = false,
                               const std::string& cluster_weights = "real");

    std::string summary() const;
};

}  // namespace pge
