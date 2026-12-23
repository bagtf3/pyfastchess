#pragma once
// Search controller runtime: the exported K5L6 init / step ONNX graphs run
// through ONNX Runtime's C++ API (CPU, one thread), so a check-in never
// leaves C++. One model per process (load_controller); each tree keeps its
// own ControllerState, the cached causal state of one search.
#include <array>
#include <memory>
#include <string>
#include <vector>

constexpr const char* CTRL_FEATURE_VERSION = "context48-v1/checkin64-v3";
constexpr int CTRL_CHECK_EVERY = 100;   // root visits between check-ins, as trained
constexpr int CTRL_WIDTH = 128;

struct ControllerModel;

// Loads the two graphs; Python (pyfastchess.load_search_controller) has
// already resolved meta.json's check-in names to columns of the compiled
// layout, and each step feeds the model those columns in that order. The
// graphs' input and output names and shapes are checked here. Replaces any
// model already loaded; trees pick it up at their next search.
void load_controller(const std::string& init_path, const std::string& step_path,
                     const std::vector<int>& cache_rows, bool two_head,
                     const std::vector<int>& columns);
const ControllerModel* controller_model();   // null until loaded
bool controller_two_head();
const std::vector<int>& controller_columns();   // empty until loaded

// The cached causal state of one search: the init graph's outputs plus the
// step graph's running sum, count and per-block conv caches, double-buffered
// so each step reads one buffer and writes the other.
class ControllerState {
public:
    void reset() { ready_ = false; }
    bool ready() const { return ready_; }
    // context: the root's 48 search-context features
    void init(const ControllerModel& m, const float* context);
    // one check-in's full 64-feature row -> head probabilities {stability, quality}
    std::array<float, 2> step(const ControllerModel& m, const float* checkin);

private:
    bool ready_ = false;
    int cur_ = 0;
    std::vector<float> p_, film_scale_, film_beta_;
    std::vector<float> sum_[2], count_[2];
    std::vector<std::vector<float>> cache_[2];
};
