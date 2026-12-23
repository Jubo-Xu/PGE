// model.cpp - stim DEM text parser and derived tables (see model.hpp).
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace pge {

namespace {

constexpr int kTimeCoordIndex = 2;
constexpr double kTimeSentinel = -10.0;

struct RawFault {
    double prob;
    std::vector<int64_t> detectors;   // may hold repeats; deduplicated later
    uint64_t obs_mask;
};

// One parsed instruction: name, numeric arguments, and target tokens.
struct Line {
    std::string name;
    std::vector<double> args;
    std::vector<std::string> targets;
};

bool parse_line(const std::string& raw, Line& out, int lineno) {
    std::string s = raw;
    const auto hash = s.find('#');
    if (hash != std::string::npos) s.erase(hash);
    // Trim.
    const auto first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return false;
    s = s.substr(first);
    // Name, optionally followed by "(args)".
    size_t i = 0;
    while (i < s.size() && s[i] != '(' && s[i] != ' ' && s[i] != '\t') ++i;
    out.name = s.substr(0, i);
    out.args.clear();
    out.targets.clear();
    if (i < s.size() && s[i] == '(') {
        const auto close = s.find(')', i);
        if (close == std::string::npos)
            throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": unterminated '('");
        std::string inner = s.substr(i + 1, close - i - 1);
        std::replace(inner.begin(), inner.end(), ',', ' ');
        std::istringstream as(inner);
        std::string tok;
        while (as >> tok) {
            char* end = nullptr;
            const double v = std::strtod(tok.c_str(), &end);
            if (end == tok.c_str() || *end != '\0')
                throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": bad argument '" + tok + "'");
            out.args.push_back(v);
        }
        i = close + 1;
    }
    std::istringstream ts(s.substr(i));
    std::string tok;
    while (ts >> tok) out.targets.push_back(tok);
    return true;
}

int64_t parse_index(const std::string& tok, int lineno) {
    char* end = nullptr;
    const long long v = std::strtoll(tok.c_str(), &end, 10);
    if (end == tok.c_str() || *end != '\0' || v < 0)
        throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": bad target '" + tok + "'");
    return v;
}

}  // namespace

Model Model::from_dem_text(const std::string& text, const Quant& quant, bool decompose,
                           const std::string& cluster_weights) {
    if (cluster_weights != "real" && cluster_weights != "ones")
        throw std::invalid_argument("cluster_weights must be 'real' or 'ones', got '" + cluster_weights + "'");

    Model m;
    m.quant = quant;
    m.decomposed = decompose;
    m.cluster_weights = cluster_weights;

    // ---- pass 1: parse -------------------------------------------------
    std::vector<RawFault> faults;
    std::map<int64_t, std::vector<double>> coords;   // declared detectors
    int64_t det_offset = 0;
    std::vector<double> coord_offset;
    int64_t max_det = -1, max_obs = -1;

    std::istringstream in(text);
    std::string raw;
    Line line;
    int lineno = 0;
    auto note_det = [&](int64_t d) { if (d > max_det) max_det = d; };
    auto note_obs = [&](int64_t l) { if (l > max_obs) max_obs = l; };

    while (std::getline(in, raw)) {
        ++lineno;
        if (!parse_line(raw, line, lineno)) continue;
        if (line.name == "error") {
            if (line.args.size() != 1)
                throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": error needs one probability");
            RawFault cur{line.args[0], {}, 0};
            bool any = false;
            auto flush = [&]() {
                faults.push_back(cur);
                cur = RawFault{line.args[0], {}, 0};
                any = false;
            };
            for (const auto& t : line.targets) {
                if (t == "^") {
                    if (decompose) flush();
                    continue;
                }
                any = true;
                if (t[0] == 'D') {
                    const int64_t d = parse_index(t.substr(1), lineno) + det_offset;
                    note_det(d);
                    cur.detectors.push_back(d);
                } else if (t[0] == 'L') {
                    const int64_t l = parse_index(t.substr(1), lineno);
                    note_obs(l);
                    if (l >= 64)
                        throw std::invalid_argument("more than 64 observables are not supported (L" + std::to_string(l) + ")");
                    cur.obs_mask |= uint64_t(1) << l;
                } else {
                    throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": bad target '" + t + "'");
                }
            }
            // An empty error is still one fault (as in the Python construction).
            (void)any;
            faults.push_back(cur);
        } else if (line.name == "detector") {
            std::vector<double> c(line.args);
            for (size_t k = 0; k < c.size() && k < coord_offset.size(); ++k) c[k] += coord_offset[k];
            for (const auto& t : line.targets) {
                if (t.empty() || t[0] != 'D')
                    throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": detector target '" + t + "'");
                const int64_t d = parse_index(t.substr(1), lineno) + det_offset;
                note_det(d);
                coords[d] = c;
            }
        } else if (line.name == "logical_observable") {
            for (const auto& t : line.targets) {
                if (t.empty() || t[0] != 'L')
                    throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": observable target '" + t + "'");
                note_obs(parse_index(t.substr(1), lineno));
            }
        } else if (line.name == "shift_detectors") {
            if (coord_offset.size() < line.args.size()) coord_offset.resize(line.args.size(), 0.0);
            for (size_t k = 0; k < line.args.size(); ++k) coord_offset[k] += line.args[k];
            for (const auto& t : line.targets) det_offset += parse_index(t, lineno);
        } else if (line.name == "repeat" || line.name == "}") {
            throw std::invalid_argument("DEM has repeat blocks: flatten it first (dem.flattened())");
        } else {
            throw std::invalid_argument("DEM line " + std::to_string(lineno) + ": unknown instruction '" + line.name + "'");
        }
    }

    m.n_det = int32_t(max_det + 1);
    m.n_obs = int32_t(max_obs + 1);
    m.n_faults = int32_t(faults.size());

    // ---- rounds (round_index_from_DEM) -----------------------------------
    std::map<int64_t, int32_t> rank;
    std::unordered_map<int64_t, int64_t> raw_t;
    int64_t n_physical = 0;
    for (const auto& [d, c] : coords) {
        const bool has_time = c.size() > kTimeCoordIndex;
        if (has_time && c[kTimeCoordIndex] == kTimeSentinel) {
            ++m.n_logical_check_nodes;
            continue;
        }
        ++n_physical;
        if (has_time) {
            const int64_t t = int64_t(c[kTimeCoordIndex]);   // truncation, as int() in Python
            raw_t[d] = t;
            rank.emplace(t, 0);
        }
    }
    {
        int32_t r = 0;
        for (auto& kv : rank) kv.second = r++;
    }
    m.time_round.assign(m.n_det, 0);
    for (const auto& [d, t] : raw_t) m.time_round[d] = rank.at(t);
    if (!rank.empty()) m.total_rounds = int32_t(rank.size());
    else m.total_rounds = n_physical > 0 ? 1 : 0;

    // ---- per-fault tables -------------------------------------------------
    m.fault_det_ptr.assign(m.n_faults + 1, 0);
    m.obs_mask.resize(m.n_faults);
    m.prob.resize(m.n_faults);
    m.weight_raw.resize(m.n_faults);
    m.weight_gap_q.resize(m.n_faults);
    m.vw_key.resize(m.n_faults);
    m.ready_round.assign(m.n_faults, 0);
    std::vector<int32_t> check_deg(m.n_det, 0);
    for (int32_t j = 0; j < m.n_faults; ++j) {
        auto& f = faults[j];
        std::sort(f.detectors.begin(), f.detectors.end());
        f.detectors.erase(std::unique(f.detectors.begin(), f.detectors.end()), f.detectors.end());
        m.fault_det_ptr[j + 1] = m.fault_det_ptr[j] + int32_t(f.detectors.size());
        for (int64_t d : f.detectors) {
            m.fault_det.push_back(int32_t(d));
            ++check_deg[d];
            m.ready_round[j] = std::max(m.ready_round[j], m.time_round[d]);
        }
        m.max_fault_degree = std::max<int32_t>(m.max_fault_degree, int32_t(f.detectors.size()));
        m.obs_mask[j] = f.obs_mask;
        m.prob[j] = f.prob;
        const double p = f.prob;
        const double w = (p > 0.0 && p < 1.0) ? std::log((1.0 - p) / p) : std::numeric_limits<double>::infinity();
        m.weight_raw[j] = w;
        if (quant.quantized()) {
            m.weight_gap_q[j] = quant.quantize_weight(w);
            const int64_t v = cluster_weights == "ones"
                                  ? quant.weight_to_vw(quant.quantize_weight(1.0))
                                  : quant.weight_to_vw(m.weight_gap_q[j]);
            m.vw_key[j] = double(v);
        } else {
            m.weight_gap_q[j] = 0;
            m.vw_key[j] = cluster_weights == "ones" ? 1.0 : w;
        }
        // Statistics.
        if (f.detectors.size() <= 1) {
            ++m.n_boundary;
        } else {
            std::set<double> ts;
            for (int64_t d : f.detectors) {
                auto it = coords.find(d);
                if (it != coords.end() && it->second.size() > kTimeCoordIndex) ts.insert(it->second[kTimeCoordIndex]);
            }
            if (ts.size() > 1) ++m.n_timelike; else ++m.n_spacelike;
        }
    }

    // ---- adjacency rows sorted by (vw_key, fault id) ---------------------
    m.check_fault_ptr.assign(m.n_det + 1, 0);
    for (int32_t d = 0; d < m.n_det; ++d) {
        m.check_fault_ptr[d + 1] = m.check_fault_ptr[d] + check_deg[d];
        m.max_check_degree = std::max(m.max_check_degree, check_deg[d]);
    }
    m.check_fault.assign(m.check_fault_ptr.back(), -1);
    {
        std::vector<int32_t> fill(m.check_fault_ptr.begin(), m.check_fault_ptr.end() - 1);
        for (int32_t j = 0; j < m.n_faults; ++j)
            for (int32_t k = m.fault_det_ptr[j]; k < m.fault_det_ptr[j + 1]; ++k)
                m.check_fault[fill[m.fault_det[k]]++] = j;
    }
    for (int32_t d = 0; d < m.n_det; ++d) {
        auto b = m.check_fault.begin() + m.check_fault_ptr[d];
        auto e = m.check_fault.begin() + m.check_fault_ptr[d + 1];
        std::sort(b, e, [&](int32_t a, int32_t c) {
            if (m.vw_key[a] != m.vw_key[c]) return m.vw_key[a] < m.vw_key[c];
            return a < c;
        });
    }

    // ---- entry positions: per fault, (detector, position) ascending -------
    m.entry_ptr = m.fault_det_ptr;
    m.entry_check.assign(m.fault_det.size(), -1);
    m.entry_pos.assign(m.fault_det.size(), -1);
    {
        std::vector<int32_t> fill(m.fault_det_ptr.begin(), m.fault_det_ptr.end() - 1);
        for (int32_t d = 0; d < m.n_det; ++d)
            for (int32_t k = m.check_fault_ptr[d]; k < m.check_fault_ptr[d + 1]; ++k) {
                const int32_t j = m.check_fault[k];
                const int32_t slot = fill[j]++;
                m.entry_check[slot] = d;
                m.entry_pos[slot] = k - m.check_fault_ptr[d];
            }
    }

    // ---- detectors by round ------------------------------------------------
    m.round_det_ptr.assign(m.total_rounds + 1, 0);
    for (int32_t d = 0; d < m.n_det; ++d) {
        const int32_t r = m.time_round[d];
        if (r >= 0 && r < m.total_rounds) ++m.round_det_ptr[r + 1];
    }
    for (int32_t r = 0; r < m.total_rounds; ++r) m.round_det_ptr[r + 1] += m.round_det_ptr[r];
    m.round_det.assign(m.round_det_ptr.back(), -1);
    {
        std::vector<int32_t> fill(m.round_det_ptr.begin(), m.round_det_ptr.end() - 1);
        for (int32_t d = 0; d < m.n_det; ++d) {
            const int32_t r = m.time_round[d];
            if (r >= 0 && r < m.total_rounds) m.round_det[fill[r]++] = d;
        }
    }
    return m;
}

std::string Model::summary() const {
    std::ostringstream os;
    os << "Model(" << n_det << " detectors, " << n_obs << " observables, " << n_faults << " faults, "
       << total_rounds << " rounds, max check degree " << max_check_degree << ", max fault degree "
       << max_fault_degree << ", " << quant.repr() << ", weights " << cluster_weights
       << (decomposed ? ", decomposed" : "") << ")";
    return os.str();
}

}  // namespace pge
