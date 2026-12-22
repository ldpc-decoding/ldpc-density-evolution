// Basin-hopping для BEC. Независимые цепи меняют рёбра, оптимизируют веса
// методом Adam и принимают предложения по правилу Метрополиса. Итог содержит
// лучшую двоичную матрицу и историю текущего и лучшего log(BER) для каждой цепи.
#pragma once

#include "trainable_density_evolution.hpp"
#include <functional>
#include <random>
#include <string>
#include <utility>

namespace bec_opt {

class BasinHoppingOptimizer {
public:
    struct Options {
        double epsilon = 0.45;
        int iterations = 20, rounds = 20, chains = 2, adam_steps = 10;
        double learning_rate = 0.03;
        int start_flips = 4, end_flips = 1;
        double start_temperature = 1, end_temperature = 0.05;
        unsigned seed = 40;
        std::string parameterization = "clip";
    };
    struct Candidate {
        Weights weights;
        BinaryMatrix binary;
        double log_ber;
    };
    struct SearchResult {
        Candidate best;
        double initial_log_ber;
        Weights current_history, best_history;
    };

    BasinHoppingOptimizer() : BasinHoppingOptimizer(Options{}) {}
    explicit BasinHoppingOptimizer(Options options)
        : options_(std::move(options)), objective_(options_.epsilon, options_.iterations)
    {
        const auto& o = options_;
        if (o.epsilon <= 0 || o.iterations < 1 || o.rounds < 1 || o.chains < 1 || o.adam_steps < 0 ||
            o.end_flips < 1 || o.start_flips < o.end_flips ||
            !(o.end_temperature > 0 && o.end_temperature <= o.start_temperature &&
              std::isfinite(o.start_temperature) && o.learning_rate > 0 && std::isfinite(o.learning_rate)) ||
            (o.parameterization != "clip" && o.parameterization != "logit"))
            throw std::invalid_argument("Invalid basin-hopping options");
    }

    std::pair<Candidate, double> refine(const Weights& initial) const
    {
        validate_weights(initial);
        auto binary = round_weights(initial);
        double score = objective_.binary_log_ber(binary);
        const double initial_score = score;
        Candidate best{initial, binary, score};
        const bool logits = options_.parameterization == "logit";
        Weights parameters = initial, weights = initial;
        Weights first(initial.size(), std::vector<double>(initial.front().size())), second = first;
        if (logits) {
            for (auto& row : parameters) {
                for (auto& v : row) {
                    if (v == 0) v = 0.001;
                    if (v == 1) v = 0.999;
                    v = std::log(v) - std::log1p(-v);
                }
            }
        }
        for (int step = 0; step < options_.adam_steps && !std::isinf(score); ++step) {
            if (logits && step == 0) weights = to_weights(parameters);
            auto value = objective_.evaluate(weights);
            if (value.mean_erasure < std::numeric_limits<double>::min()) break;
            const double correction1 = 1 - std::pow(0.9, step + 1);
            const double correction2 = 1 - std::pow(0.999, step + 1);
            for (std::size_t i = 0; i < weights.size(); ++i) {
                for (std::size_t j = 0; j < weights[i].size(); ++j) {
                    double g = value.log_gradient[i][j];
                    if (logits) g *= weights[i][j] * (1 - weights[i][j]);
                    auto& m = first[i][j];
                    auto& v = second[i][j];
                    m = 0.9 * m + 0.1 * g;
                    v = 0.999 * v + 0.001 * g * g;
                    auto& p = parameters[i][j];
                    p -= options_.learning_rate * (m / correction1) / (std::sqrt(v / correction2) + 1e-8);
                    if (!logits) p = std::clamp(p, 0.0, 1.0);
                    weights[i][j] = logits ? sigmoid(p) : p;
                }
            }
            auto rounded = round_weights(weights);
            if (rounded != binary) {
                binary = std::move(rounded);
                score = objective_.binary_log_ber(binary);
            }
            if (score <= best.log_ber) best = {weights, binary, score};
        }
        return {std::move(best), initial_score};
    }

    SearchResult optimize(const Weights& initial,
                          const std::function<void(const Candidate&)>& observe = {}) const
    {
        auto [start, initial_score] = refine(initial);
        if (observe) observe(start);
        Weights history(options_.chains, std::vector<double>(static_cast<std::size_t>(options_.rounds) + 1, start.log_ber));
        SearchResult result{start, initial_score, history, history};
        const auto cols = initial.front().size();
        const auto slots = initial.size() * cols;
        std::uniform_real_distribution<double> uniform(0, 1);
        for (int chain = 0; chain < options_.chains; ++chain) {
            std::seed_seq seed{options_.seed, static_cast<unsigned>(chain)};
            std::mt19937 rng(seed);
            Candidate current = start, best = start;
            std::vector<std::size_t> positions(slots);
            std::iota(positions.begin(), positions.end(), 0);
            for (int step = 0; step < options_.rounds; ++step) {
                if (std::isinf(best.log_ber)) {
                    std::fill(result.current_history[chain].begin() + step + 1,
                              result.current_history[chain].end(), best.log_ber);
                    std::fill(result.best_history[chain].begin() + step + 1,
                              result.best_history[chain].end(), best.log_ber);
                    break;
                }
                const double t = options_.rounds == 1 ? 0.0 : double(step) / (options_.rounds - 1);
                const auto count = static_cast<std::size_t>(std::nearbyint(
                    options_.start_flips + t * (options_.end_flips - options_.start_flips)));
                const double temperature = std::exp((1 - t) * std::log(options_.start_temperature)
                                                     + t * std::log(options_.end_temperature));
                auto weights = current.weights;
                for (std::size_t i = 0; i < std::min(count, slots); ++i) {
                    std::uniform_int_distribution<std::size_t> pick(i, slots - 1);
                    std::swap(positions[i], positions[pick(rng)]);
                    const auto row = positions[i] / cols, col = positions[i] % cols;
                    weights[row][col] = current.binary[row][col] ? 0.25 : 0.75;
                }
                auto proposal = refine(weights).first;
                if (observe) observe(proposal);
                const double increase = proposal.log_ber - current.log_ber;
                if (increase <= 0 || uniform(rng) < std::exp(-increase / temperature))
                    current = std::move(proposal);
                if (current.log_ber < best.log_ber) best = current;
                result.current_history[chain][step + 1] = current.log_ber;
                result.best_history[chain][step + 1] = best.log_ber;
            }
            if (best.log_ber < result.best.log_ber) result.best = std::move(best);
        }
        return result;
    }

private:
    Options options_;
    TrainableDensityEvolution objective_;

    static double sigmoid(double x)
    {
        const double e = std::exp(-std::abs(x));
        return x >= 0 ? 1 / (1 + e) : e / (1 + e);
    }

    static Weights to_weights(Weights parameters)
    {
        for (auto& row : parameters)
            for (auto& p : row) p = sigmoid(p);
        return parameters;
    }

    static BinaryMatrix round_weights(const Weights& weights)
    {
        BinaryMatrix matrix;
        for (const auto& row : weights) {
            auto& bits = matrix.emplace_back();
            bits.reserve(row.size());
            for (double w : row) bits.push_back(w >= 0.5);
        }
        return matrix;
    }
};

} // namespace bec_opt
