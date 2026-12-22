#pragma once
#include "metrics.hpp"
#include "../optimization/basin_hooping.hpp"
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <set>
#include <omp.h>

namespace search {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr std::array<const char*,4> names{
    "gd", "gd_continuation", "basin_hopping", "basin_hopping_continuation"
};
constexpr std::array<double,7> rates{0.0005,0.001,0.005,0.01,0.03,0.05,0.1};
constexpr int grid_size = 37;

struct Config {
    int threads = 4, iterations = 50, top = 100, lift = 100;
    int min_col = 2, min_row = 2, fractional_limit = 12;
    int epochs = 4000, rounds = 24, frames = 1000;
    int runs = 0, seconds = 47*3600, seed = 42;
    double target = 1e-7;
    bool resume = false;
    fs::path dir;
    string json() const {
        std::ostringstream s;
        s << std::setprecision(17) << "{\"version\":2,\"rows\":5,\"cols\":10"
          << ",\"threads\":" << threads << ",\"iterations\":" << iterations
          << ",\"top\":" << top << ",\"lift\":" << lift << ",\"target\":" << target
          << ",\"min_col\":" << min_col << ",\"min_row\":" << min_row
          << ",\"fractional_limit\":" << fractional_limit << ",\"epochs\":" << epochs
          << ",\"rounds\":" << rounds << ",\"frames\":" << frames << ",\"seed\":" << seed
          << ",\"runs_per_method\":" << runs << ",\"seconds\":" << seconds << "}\n";
        return s.str();
    }
};

inline void atomic_write(const fs::path& path, const string& data) {
    auto temp = path;
    temp += ".tmp";
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(temp, std::ios::binary);
    out << data;
    out.close();
    fs::rename(temp, path);
}

inline string matrix_text(const string& bits) {
    string text;
    for (int i = 0; i < rows*cols; ++i) {
        text += bits.at(i);
        text += (i+1)%cols ? ' ' : '\n';
    }
    return text;
}

struct Trial {
    int method = 0;
    uint64_t id = 0;
    unsigned seed = 0;
    double start = 0, epsilon = 0, lr = 0, step = 0;
    string initial = "random", mode = "gd";
    int adam = 0, flips = 0, fractional = -1;
    double temperature = 0, end_temperature = 0;
    int tested = 0, valid = 0;
    double best = 0;
    string status = "ok";
    string params() const {
        std::ostringstream s;
        s << std::setprecision(12) << names[method] << ',' << id << ',' << seed << ','
          << start << ',' << epsilon << ',' << lr << ',' << step << ',' << initial << ','
          << mode << ',' << adam << ',' << flips << ',' << temperature << ',' << end_temperature
          << ',' << fractional;
        return s.str();
    }
};
constexpr auto fields = "method,run,seed,start_epsilon,epsilon,lr,step,initial,mode,adam_steps,flips,temperature,end_temperature,fractional";

struct Result {
    double score;
    string bits, params;
    double elapsed;
    string key;
    Result() = default;
    Result(double threshold, string matrix, string parameters, double time)
        : score(threshold), bits(std::move(matrix)), params(std::move(parameters)), elapsed(time) {}
};
using Top = std::vector<Result>;

inline bool insert(Top& top, Result item, int limit) {
    if (int(top.size()) >= limit && top.back().score >= item.score) return false;
    for (const auto& other : top) if (other.bits == item.bits) return false;
    if (item.key.empty()) item.key = canonical(decode(item.bits));
    for (const auto& other : top)
        if (other.key == item.key) return false;
    auto pos = std::find_if(top.begin(), top.end(), [&](const Result& r){ return r.score < item.score; });
    top.insert(pos,item);
    if (int(top.size()) > limit) top.pop_back();
    return true;
}

inline string ranking(const Top& top) {
    std::ostringstream s;
    s << "rank,threshold,matrix,seconds," << fields << '\n' << std::setprecision(17);
    int rank = 0;
    for (const auto& item : top)
        s << ++rank << ',' << item.score << ',' << item.bits << ',' << item.elapsed << ',' << item.params << '\n';
    return s.str();
}

inline void save_best(const Config& cfg, const Result& item) {
    std::ostringstream s;
    s << std::setprecision(17) << "{\"threshold\":" << item.score << ",\"matrix\":\"" << item.bits
      << "\",\"seconds\":" << item.elapsed << ",\"target_erasure\":" << cfg.target;
    std::istringstream labels(fields), values(item.params);
    string label, value;
    while (std::getline(labels,label,',') && std::getline(values,value,','))
        s << ",\"" << label << "\":\"" << value << "\"";
    s << "}\n";
    atomic_write(cfg.dir/"best_result.json",s.str());
    atomic_write(cfg.dir/"best_matrix.txt",matrix_text(item.bits));
}

struct Archive {
    const Config& cfg;
    explicit Archive(const Config& config) : cfg(config) {}
    Clock::time_point started = Clock::now();
    double previous = 0;
    std::array<Top,4> leaders;
    std::mutex lock;
    double record = -1;
    double elapsed() const {
        return previous + std::chrono::duration<double>(Clock::now()-started).count();
    }

    void evaluate(Trial& job, const Matrix& h) {
        ++job.tested;
        Graph graph(h);
        if (!graph.valid(cfg.min_col,cfg.min_row)) return;
        ++job.valid;
        double score = graph.threshold(cfg.iterations,cfg.target);
        job.best = std::max(job.best,score);
        auto& top = leaders[job.method];
        std::lock_guard<std::mutex> guard(lock);
        if (int(top.size()) >= cfg.top && score <= top.back().score) return;
        Result item{score,encode(h),job.params(),elapsed()};
        if (!insert(top,item,cfg.top)) return;
        if (score > record) {
            record = score;
            std::ostringstream data;
            data << std::setprecision(17) << job.method << ' ' << score << ' ' << item.bits
                 << ' ' << item.elapsed << ' ' << item.params << '\n';
            atomic_write(cfg.dir/"record.state",data.str());
            save_best(cfg,item);
        }
    }
};

inline void gradient(Archive& archive, Trial& job, const Weights& initial) {
    const auto& cfg = archive.cfg;
    GradientOptimizer::Options opts;
    opts.learning_rate = job.lr;
    opts.max_epochs = cfg.epochs;
    opts.epsilon_start = job.start;
    opts.epsilon_max = job.method == 0 ? job.start : 0.95;
    opts.epsilon_step = job.step;
    opts.target_ber = cfg.target / 2;
    opts.iterations = cfg.iterations;
    Matrix required;
    if (job.id % 4 == 2) {
        required = PegGenerator(rows,cols,cfg.min_col).build();
        job.initial = "peg_mask";
    }
    auto trained = GradientOptimizer(opts).train(initial,nullptr,required.empty() ? nullptr : &required);
    job.epsilon = trained.epsilon;
    Matrix h(rows,std::vector<int>(cols));
    std::vector<std::pair<int,int>> fractional;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            double w = trained.weights[i][j];
            if (w > 0 && w < 1) fractional.emplace_back(i,j);
            h[i][j] = w == 1;
        }
    job.fractional = int(fractional.size());
    if (job.fractional > cfg.fractional_limit) {
        job.status = "skipped";
        return;
    }
    for (int mask = 0; mask < (1 << job.fractional); ++mask) {
        for (int k = 0; k < job.fractional; ++k) {
            auto [i,j] = fractional[k];
            h[i][j] = (mask >> k) & 1;
        }
        archive.evaluate(job,h);
    }
}

inline void hopping(Archive& archive, Trial& job, Weights weights, std::mt19937& rng) {
    const auto& cfg = archive.cfg;
    BasinHoppingOptimizer::Options opts;
    opts.chains = 1;
    opts.rounds = cfg.rounds;
    opts.iterations = cfg.iterations;
    opts.learning_rate = job.lr;
    opts.adam_steps = job.adam = std::array<int,4>{10,25,50,100}[rng()%4];
    opts.parameterization = job.mode = rng()%2 ? "clip" : "logit";
    opts.start_flips = job.flips = std::array<int,4>{2,4,6,10}[rng()%4];
    opts.start_temperature = job.temperature = rng()%2 ? 1.0 : 0.25;
    opts.end_temperature = job.end_temperature = rng()%2 ? 0.05 : 0.01;
    std::set<string> seen;
    while (true) {
        opts.epsilon = job.epsilon;
        opts.seed = rng();
        auto result = BasinHoppingOptimizer(opts).optimize(weights, [&](const auto& proposal) {
            if (seen.insert(encode(proposal.binary)).second) archive.evaluate(job,proposal.binary);
        });
        if (job.method == 2 || result.best.log_ber > std::log(cfg.target/2) || job.epsilon >= 0.95)
            break;
        // Skip levels already passed by the same binary solution.
        weights = std::move(result.best.weights);
        double passed = Graph(result.best.binary).threshold(cfg.iterations,cfg.target);
        do {
            job.epsilon = std::min(0.95,job.epsilon+job.step);
        } while (job.epsilon < passed && job.epsilon < 0.95);
    }
}

// Input pool is frozen for the scheduling interval. Each method restarts
// from its own winners so comparisons do not leak results across methods.
inline Trial run(Archive& archive, int method, uint64_t id, const Top& pool, double progress) {
    Trial job;
    job.method = method;
    job.id = id;
    job.seed = archive.cfg.seed + unsigned(4*id+method)*2654435761u;
    std::mt19937 rng(job.seed);
    job.lr = rates[(id/grid_size + id%grid_size) % rates.size()];
    job.start = (50 + 25*((id*17)%grid_size))/1000.;
    job.step = 0.005;
    Weights initial;
    if (id >= grid_size && progress >= 0.05 && !pool.empty() && id%5 != 0) {
        const auto& parent = pool[rng()%pool.size()];
        std::istringstream fields_in(parent.params);
        string field;
        for (int i = 0; i < 5; ++i) std::getline(fields_in,field,',');
        double center = std::stod(field);
        double grid = progress < 0.35 ? 0.005 : progress < 0.70 ? 0.001 : 0.0001;
        int offset = int(rng()%11)-5;
        job.start = std::clamp(std::round(center/grid)*grid + offset*grid,0.05,0.95);
        std::getline(fields_in,field,',');
        job.lr = rng()%2 ? std::stod(field) : rates[rng()%rates.size()];
        job.step = std::max(grid,0.001);
        if (progress >= 0.70 && id%2) {
            job.initial = parent.bits;
            initial = as_weights(decode(parent.bits));
            for (int k = 0; k < 3; ++k) initial[rng()%rows][rng()%cols] = 0.5;
        }
    }
    job.epsilon = job.start;
    if (initial.empty() && id%4 == 0) {
        job.initial = "peg";
        initial = as_weights(PegGenerator().build());
        std::uniform_real_distribution<double> jitter(0,0.15);
        for (auto& row : initial)
            for (auto& w : row) w = w ? 1-jitter(rng) : jitter(rng);
    }
    if (initial.empty()) initial = GradientOptimizer::initial_weights(rows,cols,job.seed);
    try {
        if (method < 2) gradient(archive,job,initial);
        else hopping(archive,job,initial,rng);
    } catch (const std::overflow_error&) {
        job.status = "overflow";
    }
    if (job.status == "ok" && !job.valid) job.status = "filtered";
    return job;
}
} // namespace search
