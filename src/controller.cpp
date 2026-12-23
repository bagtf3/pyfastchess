#include "controller.hpp"

#include <cmath>
#include <filesystem>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>

struct ControllerModel {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "pyfastchess_controller"};
    Ort::Session init{nullptr};
    Ort::Session step{nullptr};
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int> cache_rows;
    std::vector<int> columns;
    bool two_head = true;
    std::vector<std::string> init_in, init_out, step_in, step_out;
};

namespace {

std::unique_ptr<ControllerModel> g_model;

Ort::SessionOptions session_options() {
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(1);
    so.SetInterOpNumThreads(1);
    so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return so;
}

std::vector<std::string> io_names(Ort::Session& s, bool inputs) {
    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n = inputs ? s.GetInputCount() : s.GetOutputCount();
    std::vector<std::string> out;
    for (size_t i = 0; i < n; ++i)
        out.emplace_back(inputs ? s.GetInputNameAllocated(i, alloc).get()
                                : s.GetOutputNameAllocated(i, alloc).get());
    return out;
}

std::vector<int64_t> io_shape(Ort::Session& s, bool inputs, size_t i) {
    return (inputs ? s.GetInputTypeInfo(i) : s.GetOutputTypeInfo(i))
        .GetTensorTypeAndShapeInfo().GetShape();
}

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("search controller: " + what);
}

std::vector<const char*> c_names(const std::vector<std::string>& v) {
    std::vector<const char*> out;
    for (const auto& s : v) out.push_back(s.c_str());
    return out;
}

Ort::Value tensor(const ControllerModel& m, std::vector<float>& buf,
                  std::initializer_list<int64_t> shape) {
    return Ort::Value::CreateTensor<float>(m.mem, buf.data(), buf.size(),
                                           shape.begin(), shape.size());
}

}  // namespace

void load_controller(const std::string& init_path, const std::string& step_path,
                     const std::vector<int>& cache_rows, bool two_head,
                     const std::vector<int>& columns) {
    expect(!columns.empty(), "no check-in columns");
    for (int c : columns)
        expect(c >= 0 && c < 64, "check-in column out of range");
    auto m = std::make_unique<ControllerModel>();
    const auto so = session_options();
    m->init = Ort::Session(m->env, std::filesystem::path(init_path).c_str(), so);
    m->step = Ort::Session(m->env, std::filesystem::path(step_path).c_str(), so);
    m->cache_rows = cache_rows;
    m->two_head = two_head;
    m->columns = columns;
    m->init_in = io_names(m->init, true);
    m->init_out = io_names(m->init, false);
    m->step_in = io_names(m->step, true);
    m->step_out = io_names(m->step, false);

    const size_t nb = cache_rows.size();
    expect(m->init_in == std::vector<std::string>{"context"}, "init graph input must be 'context'");
    expect(m->init_out == (std::vector<std::string>{"p", "film_scale", "film_beta"}),
           "init graph outputs must be p, film_scale, film_beta");
    std::vector<std::string> want_in{"checkin", "p", "film_scale", "film_beta", "sum", "count"};
    std::vector<std::string> want_out{"logits", "sum_out", "count_out"};
    for (size_t i = 0; i < nb; ++i) {
        want_in.push_back("cache" + std::to_string(i));
        want_out.push_back("cache" + std::to_string(i) + "_out");
    }
    expect(m->step_in == want_in, "step graph inputs do not match the exported layout");
    expect(m->step_out == want_out, "step graph outputs do not match the exported layout");
    expect(io_shape(m->init, true, 0) == (std::vector<int64_t>{1, 48}), "context must be (1, 48)");
    expect(io_shape(m->step, true, 0) ==
               (std::vector<int64_t>{1, static_cast<int64_t>(columns.size())}),
           "check-in width must equal the number of meta.json check-in names");
    expect(io_shape(m->step, false, 0) == (std::vector<int64_t>{1, 2}), "logits must be (1, 2)");
    expect(io_shape(m->init, false, 1) == (std::vector<int64_t>{static_cast<int64_t>(nb), CTRL_WIDTH}),
           "film_scale rows must equal the number of conv blocks");
    for (size_t i = 0; i < nb; ++i)
        expect(io_shape(m->step, true, 6 + i) ==
                   (std::vector<int64_t>{cache_rows[i], CTRL_WIDTH}),
               "cache" + std::to_string(i) + " shape does not match cache_rows");
    g_model = std::move(m);
}

const ControllerModel* controller_model() { return g_model.get(); }
bool controller_two_head() { return g_model && g_model->two_head; }
const std::vector<int>& controller_columns() {
    static const std::vector<int> none;
    return g_model ? g_model->columns : none;
}

void ControllerState::init(const ControllerModel& m, const float* context) {
    const size_t nb = m.cache_rows.size();
    p_.assign(CTRL_WIDTH, 0.0f);
    film_scale_.assign(nb * CTRL_WIDTH, 0.0f);
    film_beta_.assign(nb * CTRL_WIDTH, 0.0f);
    std::vector<float> ctx(context, context + 48);
    Ort::Value in = tensor(m, ctx, {1, 48});
    std::array<Ort::Value, 3> out{tensor(m, p_, {1, CTRL_WIDTH}),
                                  tensor(m, film_scale_, {static_cast<int64_t>(nb), CTRL_WIDTH}),
                                  tensor(m, film_beta_, {static_cast<int64_t>(nb), CTRL_WIDTH})};
    const auto in_names = c_names(m.init_in);
    const auto out_names = c_names(m.init_out);
    Ort::Session& s = const_cast<Ort::Session&>(m.init);
    s.Run(Ort::RunOptions{nullptr}, in_names.data(), &in, 1, out_names.data(), out.data(), 3);

    for (int b = 0; b < 2; ++b) {
        sum_[b].assign(CTRL_WIDTH, 0.0f);
        count_[b].assign(1, 0.0f);
        cache_[b].resize(nb);
        for (size_t i = 0; i < nb; ++i)
            cache_[b][i].assign(static_cast<size_t>(m.cache_rows[i]) * CTRL_WIDTH, 0.0f);
    }
    cur_ = 0;
    ready_ = true;
}

std::array<float, 2> ControllerState::step(const ControllerModel& m, const float* checkin) {
    const size_t nb = m.cache_rows.size();
    const int nxt = cur_ ^ 1;
    std::vector<float> ck(m.columns.size());
    for (size_t j = 0; j < m.columns.size(); ++j) ck[j] = checkin[m.columns[j]];
    std::vector<float> logits(2, 0.0f);

    std::vector<Ort::Value> in, out;
    in.reserve(6 + nb);
    out.reserve(3 + nb);
    in.push_back(tensor(m, ck, {1, static_cast<int64_t>(ck.size())}));
    in.push_back(tensor(m, p_, {1, CTRL_WIDTH}));
    in.push_back(tensor(m, film_scale_, {static_cast<int64_t>(nb), CTRL_WIDTH}));
    in.push_back(tensor(m, film_beta_, {static_cast<int64_t>(nb), CTRL_WIDTH}));
    in.push_back(tensor(m, sum_[cur_], {1, CTRL_WIDTH}));
    in.push_back(tensor(m, count_[cur_], {1, 1}));
    out.push_back(tensor(m, logits, {1, 2}));
    out.push_back(tensor(m, sum_[nxt], {1, CTRL_WIDTH}));
    out.push_back(tensor(m, count_[nxt], {1, 1}));
    for (size_t i = 0; i < nb; ++i) {
        in.push_back(tensor(m, cache_[cur_][i], {m.cache_rows[i], CTRL_WIDTH}));
        out.push_back(tensor(m, cache_[nxt][i], {m.cache_rows[i], CTRL_WIDTH}));
    }
    const auto in_names = c_names(m.step_in);
    const auto out_names = c_names(m.step_out);
    Ort::Session& s = const_cast<Ort::Session&>(m.step);
    s.Run(Ort::RunOptions{nullptr}, in_names.data(), in.data(), in.size(),
          out_names.data(), out.data(), out.size());
    cur_ = nxt;
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    return {sigmoid(logits[0]), sigmoid(logits[1])};
}
