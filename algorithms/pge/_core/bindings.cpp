// bindings.cpp - pybind11 module pge._core.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "batch.hpp"
#include "model.hpp"
#include "quant.hpp"
#include "stream.hpp"
#include "threaded.hpp"

namespace py = pybind11;
using namespace pge;

namespace {

// Copy a vector into a fresh numpy array (the model is static and small, so
// a copy at access time is simpler than sharing ownership).
template <class T>
py::array_t<T> to_numpy(const std::vector<T>& v) {
    py::array_t<T> a(py::ssize_t(v.size()));
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

// Hand a vector to numpy without copying: the array owns the heap vector.
template <class T>
py::array_t<T> steal(std::vector<T>&& v, std::vector<py::ssize_t> shape) {
    auto* heap = new std::vector<T>(std::move(v));
    py::capsule cap(heap, [](void* p) { delete static_cast<std::vector<T>*>(p); });
    std::vector<py::ssize_t> strides(shape.size());
    py::ssize_t st = sizeof(T);
    for (size_t i = shape.size(); i-- > 0;) { strides[i] = st; st *= shape[i]; }
    return py::array_t<T>(shape, strides, heap->data(), cap);
}

py::dict result_to_dict(BatchResult&& r, const BatchOptions& opt) {
    py::dict d;
    const py::ssize_t S = r.shots, R = r.rounds, O = r.n_obs;
    d["gap"] = steal(std::move(r.gap), {S});
    if (!r.gap_per_obs.empty()) d["gap_per_obs"] = steal(std::move(r.gap_per_obs), {S, O});
    if (!r.trajectory.empty()) d["trajectory"] = steal(std::move(r.trajectory), {S, R});
    if (!r.trajectory_per_obs.empty()) d["trajectory_per_obs"] = steal(std::move(r.trajectory_per_obs), {S, R, O});
    d["n_null_logical"] = steal(std::move(r.n_null_logical), {S});
    d["n_null_stab"] = steal(std::move(r.n_null_stab), {S});
    d["n_null_logical_obs"] = steal(std::move(r.n_null_logical_obs), {S, O});
    if (!r.termination_round.empty()) d["termination_round"] = steal(std::move(r.termination_round), {S});
    d["stuck"] = steal(std::move(r.stuck), {S});
    if (opt.stats) {
        py::dict st;
        st["n_steps"] = steal(std::move(r.n_steps), {S});
        st["n_clusters"] = steal(std::move(r.n_clusters), {S});
        st["n_valid_clusters"] = steal(std::move(r.n_valid_clusters), {S});
        st["max_cluster_dets"] = steal(std::move(r.max_cluster_dets), {S});
        st["max_cluster_faults"] = steal(std::move(r.max_cluster_faults), {S});
        st["max_total_rows"] = steal(std::move(r.max_total_rows), {S});
        st["first_round_le"] = steal(std::move(r.first_round_le), {S});
        st["max_growing"] = steal(std::move(r.max_growing), {S});
        st["n_rows_scanned"] = steal(std::move(r.n_rows_scanned), {S});
        st["n_rows_processed"] = steal(std::move(r.n_rows_processed), {S});
        st["n_candidates"] = steal(std::move(r.n_candidates), {S});
        d["stats"] = st;
    }
    if (opt.null_vectors) {
        py::dict nv;
        const py::ssize_t N = py::ssize_t(r.nv_cluster.size()), F = py::ssize_t(r.nv_fault.size());
        nv["shot_ptr"] = steal(std::move(r.nv_shot_ptr), {S + 1});
        nv["cluster"] = steal(std::move(r.nv_cluster), {N});
        nv["round"] = steal(std::move(r.nv_round), {N});
        nv["n_faults"] = steal(std::move(r.nv_n_faults), {N});
        nv["flip"] = steal(std::move(r.nv_flip), {N});
        nv["weight"] = steal(std::move(r.nv_weight), {N});
        nv["fault_ptr"] = steal(std::move(r.nv_fault_ptr), {N + 1});
        nv["fault"] = steal(std::move(r.nv_fault), {F});
        d["null_vectors"] = nv;
    }
    return d;
}

py::dict schedule_to_dict(ScheduleResult&& r) {
    py::dict d;
    const py::ssize_t S = r.shots, O = r.n_obs;
    d["gap"] = steal(std::move(r.gap), {S});
    if (!r.gap_per_obs.empty()) d["gap_per_obs"] = steal(std::move(r.gap_per_obs), {S, O});
    d["rejected"] = steal(std::move(r.rejected), {S});
    d["stuck"] = steal(std::move(r.stuck), {S});
    d["decided"] = steal(std::move(r.decided), {S});
    d["decision_round"] = steal(std::move(r.decision_round), {S});
    d["rounds_fed"] = steal(std::move(r.rounds_fed), {S});
    d["end_step"] = steal(std::move(r.end_step), {S});
    d["after_last"] = steal(std::move(r.after_last), {S});
    d["n_steps"] = steal(std::move(r.n_steps), {S});
    d["first_round_le"] = steal(std::move(r.first_round_le), {S});
    d["n_null_logical"] = steal(std::move(r.n_null_logical), {S});
    return d;
}

// ---------------------------------------------------------------- stream
// The shot's results so far, same names as one row of run_batch's output.
template <bool FIXED>
py::dict stream_result(const Stream<FIXED>& s) {
    const auto& eng = s.engine();
    const int n_obs = eng.n_obs();
    py::dict d;
    d["gap"] = s.gap();
    if (s.rule().has_per_obs()) {
        std::vector<double> obs(std::max(n_obs, 1));
        s.gap_per_obs(obs.data());
        obs.resize(n_obs);
        d["gap_per_obs"] = steal(std::move(obs), {py::ssize_t(n_obs)});
    } else {
        d["gap_per_obs"] = py::none();
    }
    int64_t nl = 0, ns = 0;
    std::vector<int64_t> cnt(std::max(n_obs, 1));
    eng.null_counts(nl, ns, cnt.data());
    cnt.resize(n_obs);
    d["n_null_logical"] = nl;
    d["n_null_stab"] = ns;
    d["n_null_logical_obs"] = steal(std::move(cnt), {py::ssize_t(n_obs)});
    d["rejected"] = s.rejected();
    d["first_round_le"] = s.first_round_le();
    d["stuck"] = s.stuck();
    d["round"] = s.round();
    d["n_steps"] = s.n_steps();
    d["decided"] = s.decided();
    d["decision_round"] = s.decision_round();
    d["decision_step"] = s.decision_step();
    const ShotStats st = eng.stats();
    py::dict stats;
    stats["n_steps"] = st.n_grow_one_step;
    stats["n_clusters"] = st.n_total_clusters;
    stats["n_valid_clusters"] = st.n_active_valid_clusters;
    stats["max_cluster_dets"] = st.max_cluster_check_nodes;
    stats["max_cluster_faults"] = st.max_cluster_fault_nodes;
    stats["max_total_rows"] = st.max_total_rref_rows;
    stats["first_round_le"] = st.first_round_logical_error_anywhere;
    stats["max_growing"] = st.max_growing;
    stats["n_rows_scanned"] = st.n_boundary_rows_scanned;
    stats["n_rows_processed"] = st.n_rows_processed;
    stats["n_candidates"] = st.n_candidates;
    d["stats"] = stats;
    return d;
}

// Read-only snapshot of the clusters (inspection / visualisation).
template <bool FIXED>
py::dict stream_snapshot(const Stream<FIXED>& s) {
    const auto& eng = s.engine();
    const auto& num = eng.num();
    py::list clusters;
    int32_t id = 0;
    for (const auto& c : eng.clusters()) {
        py::dict e;
        e["id"] = id++;
        e["active"] = c.active;
        if (!c.active) { clusters.append(e); continue; }
        e["valid"] = c.valid;
        e["paused"] = c.paused;
        e["unblock_round"] = c.unblock_round;
        e["overgrow_budget"] = c.overgrow_budget;
        e["seed"] = c.seed;
        e["n_faults"] = c.n_faults;
        e["n_null_logical"] = c.n_logical_errors;
        e["n_null_stab"] = c.n_stabilizers;
        e["first_round_le"] = c.first_round_le;
        e["gap"] = c.n_logical_errors > 0 ? num.gap_to_float(c.min_gap)
                                          : std::numeric_limits<double>::infinity();
        e["dets"] = to_numpy(c.dets);
        std::vector<int32_t> boundary;
        for (int32_t d : c.dets) if (eng.is_boundary(d)) boundary.push_back(d);
        e["boundary"] = to_numpy(boundary);
        e["faults"] = to_numpy(c.faults);
        clusters.append(e);
    }
    // Logical-flipping null vectors found so far (record_null only).
    py::list null_vectors;
    {
        const auto& recs = eng.null_records();
        const auto& fl = eng.null_faults();
        size_t pos = 0;
        for (const auto& r : recs) {
            py::dict e;
            e["cluster"] = r.cluster;
            e["round"] = r.round;
            e["flip"] = r.flip_mask;
            e["weight"] = r.weight;
            e["faults"] = to_numpy(std::vector<int32_t>(fl.begin() + pos, fl.begin() + pos + r.n_faults));
            pos += size_t(r.n_faults);
            null_vectors.append(e);
        }
    }
    py::dict d;
    d["round"] = s.round();
    d["n_steps"] = s.n_steps();
    d["clusters"] = clusters;
    d["owner"] = to_numpy(eng.owners());
    d["null_vectors"] = null_vectors;
    return d;
}

template <bool FIXED>
void bind_stream(py::module_& mod, const char* name) {
    using S = Stream<FIXED>;
    py::class_<S>(mod, name)
        .def(py::init([](const Model& m, int ogs, int bps, const GapRule& rule, double threshold,
                         bool record_faults, bool record_null) {
                 if (m.quant.quantized() != FIXED) throw std::invalid_argument("stream type does not match the model's quant");
                 return new S(m, ogs, bps, rule, threshold, record_faults, record_null);
             }),
             py::arg("model"), py::arg("over_grow_step"), py::arg("bits_per_step"), py::arg("rule"),
             py::arg("threshold"), py::arg("record_faults") = false, py::arg("record_null") = false,
             py::keep_alive<1, 2>())
        .def("begin", &S::begin)
        .def("feed_round",
             [](S& s, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> word) {
                 if (word.ndim() != 1) throw std::invalid_argument("round word must be a 1-D uint8 array");
                 s.feed_round(word.data(), size_t(word.shape(0)));
             }, py::arg("word"))
        .def("step", [](S& s, int64_t budget) {
                 py::gil_scoped_release release;
                 return s.step(budget);
             }, py::arg("budget") = 1)
        .def_property_readonly("round", &S::round)
        .def_property_readonly("n_steps", &S::n_steps)
        .def_property_readonly("decided", &S::decided)
        .def_property_readonly("decision_round", &S::decision_round)
        .def_property_readonly("decision_step", &S::decision_step)
        .def_property_readonly("stuck", &S::stuck)
        .def_property_readonly("rejected", &S::rejected)
        .def_property_readonly("first_round_le", &S::first_round_le)
        .def_property_readonly("gap", &S::gap)
        .def_property_readonly("gap_per_obs", [](const S& s) -> py::object {
                 if (!s.rule().has_per_obs()) return py::none();
                 std::vector<double> obs(std::max(s.engine().n_obs(), 1));
                 s.gap_per_obs(obs.data());
                 obs.resize(s.engine().n_obs());
                 return steal(std::move(obs), {py::ssize_t(s.engine().n_obs())});
             })
        .def("result", &stream_result<FIXED>)
        .def("snapshot", &stream_snapshot<FIXED>);
}

// ---------------------------------------------------------------- threaded stream
py::dict stream_result_to_dict(const StreamResult& r, bool per_obs) {
    py::dict d;
    d["shot"] = r.shot;
    d["gap"] = r.gap;
    if (per_obs) d["gap_per_obs"] = to_numpy(r.gap_per_obs);
    else d["gap_per_obs"] = py::none();
    d["rejected"] = r.rejected;
    d["stuck"] = r.stuck;
    d["decided"] = r.decided;
    d["decision_round"] = r.decision_round;
    d["rounds_fed"] = r.rounds_fed;
    d["n_steps"] = r.n_steps;
    d["first_round_le"] = r.first_round_le;
    d["t_begin"] = r.t_begin;
    d["t_last_round"] = r.t_last_round;
    d["t_result"] = r.t_result;
    return d;
}

template <bool FIXED>
void bind_threaded(py::module_& mod, const char* name) {
    using T = ThreadedStream<FIXED>;
    py::class_<T>(mod, name)
        .def(py::init([](const Model& m, int ogs, int bps, const GapRule& rule, double threshold,
                         size_t queue_rounds, py::object on_result) {
                 if (m.quant.quantized() != FIXED) throw std::invalid_argument("stream type does not match the model's quant");
                 typename T::Callback cb;
                 if (!on_result.is_none()) {
                     const bool per_obs = rule.has_per_obs();
                     // Runs on the engine thread: take the GIL, hand over a dict.
                     cb = [f = py::reinterpret_borrow<py::object>(on_result), per_obs](const StreamResult& r) {
                         py::gil_scoped_acquire acquire;
                         f(stream_result_to_dict(r, per_obs));
                     };
                 }
                 return new T(m, ogs, bps, rule, threshold, queue_rounds, std::move(cb));
             }),
             py::arg("model"), py::arg("over_grow_step"), py::arg("bits_per_step"), py::arg("rule"),
             py::arg("threshold"), py::arg("queue_rounds"), py::arg("on_result") = py::none(),
             py::keep_alive<1, 2>())
        .def("begin", [](T& t) { py::gil_scoped_release release; return t.begin(); })
        .def("feed_round",
             [](T& t, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> word) {
                 if (word.ndim() != 1) throw std::invalid_argument("round word must be a 1-D uint8 array");
                 const uint8_t* p = word.data();
                 const size_t n = size_t(word.shape(0));
                 py::gil_scoped_release release;       // may block on a full queue
                 return t.feed_round(p, n);
             }, py::arg("word"))
        .def("is_open", &T::is_open, py::arg("shot"))
        .def_property_readonly("begun", &T::begun)
        .def_property_readonly("pending", &T::pending)
        .def_property_readonly("idle", &T::idle)
        .def_property_readonly("rounds_fed", &T::rounds_fed_of_current)
        .def_property_readonly("closed", &T::closed)
        .def("next_result",
             [](T& t, double timeout_s, bool per_obs) -> py::object {
                 std::optional<StreamResult> r;
                 {
                     py::gil_scoped_release release;
                     r = t.next_result(timeout_s);
                 }
                 if (!r) return py::none();
                 return stream_result_to_dict(*r, per_obs);
             }, py::arg("timeout_s"), py::arg("per_obs"))
        .def("results",
             [](T& t, bool per_obs) {
                 std::vector<StreamResult> rs;
                 {
                     py::gil_scoped_release release;
                     rs = t.results();
                 }
                 py::list out;
                 for (const StreamResult& r : rs) out.append(stream_result_to_dict(r, per_obs));
                 return out;
             }, py::arg("per_obs"))
        .def("close", [](T& t) { py::gil_scoped_release release; t.close(); })
        .def("rethrow", &T::rethrow);
}

}  // namespace

PYBIND11_MODULE(_core, mod) {
    mod.doc() = "PGE core: C++ implementation of the Prior Gap Estimator";

    py::class_<Quant>(mod, "Quant", "Fixed-point number system (see quant.hpp)")
        .def_static("float64", &Quant::float64)
        .def_static("fixed", &Quant::fixed, py::arg("frac_bits"), py::arg("weight_bits"),
                    py::arg("gap_bits") = -1, py::arg("vw_bits") = -1)
        .def_property_readonly("quantized", &Quant::quantized)
        .def_property_readonly("frac_bits", [](const Quant& q) -> py::object {
            if (!q.quantized()) return py::none();
            return py::int_(q.frac_bits);
        })
        .def_property_readonly("weight_bits", [](const Quant& q) -> py::object {
            if (!q.quantized()) return py::none();
            return py::int_(q.weight_bits);
        })
        .def_property_readonly("vw_bits", [](const Quant& q) -> py::object {
            if (!q.quantized()) return py::none();
            return py::int_(q.vw_bits);
        })
        .def_property_readonly("gap_bits", [](const Quant& q) -> py::object {
            if (!q.quantized()) return py::none();
            return py::int_(q.gap_bits);
        })
        .def_property_readonly("delta", &Quant::delta)
        .def("quantize_weight", &Quant::quantize_weight)
        .def("quantize_gap_threshold", &Quant::quantize_gap_threshold)
        .def("weight_to_gap", &Quant::weight_to_gap)
        .def("weight_to_vw", &Quant::weight_to_vw)
        .def("gap_add", &Quant::gap_add)
        .def("vw_add", &Quant::vw_add)
        .def("weight_to_float", &Quant::weight_to_float)
        .def("vw_to_float", &Quant::vw_to_float)
        .def("gap_to_float", &Quant::gap_to_float)
        .def("__repr__", &Quant::repr)
        .def("__eq__", [](const Quant& a, const Quant& b) {
            return a.frac_bits == b.frac_bits && a.weight_bits == b.weight_bits &&
                   a.vw_bits == b.vw_bits && a.gap_bits == b.gap_bits;
        });

    py::class_<Model>(mod, "Model", "Parsed detector error model with the derived tables (see model.hpp)")
        .def_static("from_dem_text", &Model::from_dem_text, py::arg("text"), py::arg("quant"),
                    py::arg("decompose") = false, py::arg("cluster_weights") = "real")
        .def_property_readonly("quant", [](const Model& m) { return m.quant; })
        .def_readonly("decomposed", &Model::decomposed)
        .def_readonly("cluster_weights", &Model::cluster_weights)
        .def_readonly("n_det", &Model::n_det)
        .def_readonly("n_obs", &Model::n_obs)
        .def_readonly("n_faults", &Model::n_faults)
        .def_readonly("total_rounds", &Model::total_rounds)
        .def_readonly("max_check_degree", &Model::max_check_degree)
        .def_readonly("max_fault_degree", &Model::max_fault_degree)
        .def_readonly("n_boundary", &Model::n_boundary)
        .def_readonly("n_timelike", &Model::n_timelike)
        .def_readonly("n_spacelike", &Model::n_spacelike)
        .def_readonly("n_logical_check_nodes", &Model::n_logical_check_nodes)
        .def_property_readonly("time_round", [](const Model& m) { return to_numpy(m.time_round); })
        .def_property_readonly("fault_det_ptr", [](const Model& m) { return to_numpy(m.fault_det_ptr); })
        .def_property_readonly("fault_det", [](const Model& m) { return to_numpy(m.fault_det); })
        .def_property_readonly("obs_mask", [](const Model& m) { return to_numpy(m.obs_mask); })
        .def_property_readonly("prob", [](const Model& m) { return to_numpy(m.prob); })
        .def_property_readonly("weight_raw", [](const Model& m) { return to_numpy(m.weight_raw); })
        .def_property_readonly("weight_gap_q", [](const Model& m) { return to_numpy(m.weight_gap_q); })
        .def_property_readonly("vw_key", [](const Model& m) { return to_numpy(m.vw_key); })
        .def_property_readonly("ready_round", [](const Model& m) { return to_numpy(m.ready_round); })
        .def_property_readonly("check_fault_ptr", [](const Model& m) { return to_numpy(m.check_fault_ptr); })
        .def_property_readonly("check_fault", [](const Model& m) { return to_numpy(m.check_fault); })
        .def_property_readonly("entry_ptr", [](const Model& m) { return to_numpy(m.entry_ptr); })
        .def_property_readonly("entry_check", [](const Model& m) { return to_numpy(m.entry_check); })
        .def_property_readonly("entry_pos", [](const Model& m) { return to_numpy(m.entry_pos); })
        .def_property_readonly("round_det_ptr", [](const Model& m) { return to_numpy(m.round_det_ptr); })
        .def_property_readonly("round_det", [](const Model& m) { return to_numpy(m.round_det); })
        .def("round_dets", [](const Model& m, int r) {
                 if (r < 0 || r >= m.total_rounds) throw py::index_error("round out of range");
                 return to_numpy(std::vector<int32_t>(m.round_det.begin() + m.round_det_ptr[r],
                                                      m.round_det.begin() + m.round_det_ptr[r + 1]));
             }, py::arg("round"), "Detector indices of a round, in index order (the round word's bit order)")
        .def("round_word_bytes", &Model::round_word_bytes, py::arg("round"))
        .def("summary", &Model::summary)
        .def("__repr__", &Model::summary);

    py::enum_<GapType>(mod, "GapType")
        .value("binary", GapType::Binary)
        .value("prior_weight", GapType::PriorWeight)
        .value("fault_prior_weight", GapType::FaultPriorWeight)
        .value("fault_virtual_weight", GapType::FaultVirtualWeight)
        .value("num_check", GapType::NumCheck)
        .value("num_fault", GapType::NumFault);

    py::class_<GapRule>(mod, "GapRule")
        .def(py::init<>())
        .def_readwrite("gap_type", &GapRule::gap_type)
        .def_readwrite("aggregate", &GapRule::aggregate)
        .def_readwrite("normalize", &GapRule::normalize)
        .def_property_readonly("has_per_obs", &GapRule::has_per_obs);

    py::enum_<StreamStatus>(mod, "StreamStatus")
        .value("Decided", StreamStatus::Decided)
        .value("Idle", StreamStatus::Idle)
        .value("Stuck", StreamStatus::Stuck)
        .value("BudgetUsed", StreamStatus::BudgetUsed);
    bind_stream<false>(mod, "StreamFloat");
    bind_stream<true>(mod, "StreamFixed");
    bind_threaded<false>(mod, "ThreadedStreamFloat");
    bind_threaded<true>(mod, "ThreadedStreamFixed");

    py::class_<BatchOptions>(mod, "BatchOptions")
        .def(py::init<>())
        .def_readwrite("over_grow_step", &BatchOptions::over_grow_step)
        .def_readwrite("bits_per_step", &BatchOptions::bits_per_step)
        .def_readwrite("gap_type", &BatchOptions::gap_type)
        .def_readwrite("aggregate", &BatchOptions::aggregate)
        .def_readwrite("normalize", &BatchOptions::normalize)
        .def_readwrite("trajectory", &BatchOptions::trajectory)
        .def_readwrite("per_obs", &BatchOptions::per_obs)
        .def_readwrite("stats", &BatchOptions::stats)
        .def_readwrite("null_vectors", &BatchOptions::null_vectors)
        .def_readwrite("threshold", &BatchOptions::threshold)
        .def_readwrite("early_stop", &BatchOptions::early_stop)
        .def_readwrite("threads", &BatchOptions::threads);

    py::class_<ScheduleOptions>(mod, "ScheduleOptions")
        .def(py::init<>())
        .def_readwrite("over_grow_step", &ScheduleOptions::over_grow_step)
        .def_readwrite("bits_per_step", &ScheduleOptions::bits_per_step)
        .def_readwrite("gap_type", &ScheduleOptions::gap_type)
        .def_readwrite("aggregate", &ScheduleOptions::aggregate)
        .def_readwrite("normalize", &ScheduleOptions::normalize)
        .def_readwrite("threshold", &ScheduleOptions::threshold)
        .def_readwrite("arrival", &ScheduleOptions::arrival)
        .def_readwrite("threads", &ScheduleOptions::threads);

    mod.def("simulate_schedule",
            [](const Model& model, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> packed,
               const ScheduleOptions& opt) {
                if (packed.ndim() != 2) throw std::invalid_argument("packed must be 2-D (shots, bytes)");
                const int64_t shots = packed.shape(0), bytes = packed.shape(1);
                ScheduleResult r;
                {
                    py::gil_scoped_release release;
                    r = simulate_schedule(model, packed.data(), shots, bytes, opt);
                }
                return schedule_to_dict(std::move(r));
            },
            py::arg("model"), py::arg("packed"), py::arg("options"),
            "Arrival-schedule simulation of bit-packed shots (see batch.hpp); dict of numpy arrays.");

    mod.def("run_batch",
            [](const Model& model, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> packed,
               const BatchOptions& opt) {
                if (packed.ndim() != 2) throw std::invalid_argument("packed must be 2-D (shots, bytes)");
                const int64_t shots = packed.shape(0), bytes = packed.shape(1);
                BatchResult r;
                {
                    py::gil_scoped_release release;
                    r = run_batch(model, packed.data(), shots, bytes, opt);
                }
                return result_to_dict(std::move(r), opt);
            },
            py::arg("model"), py::arg("packed"), py::arg("options"),
            "Run a batch of bit-packed shots; returns a dict of numpy arrays.");
}
