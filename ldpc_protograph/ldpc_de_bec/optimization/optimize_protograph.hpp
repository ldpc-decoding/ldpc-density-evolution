// Обучение протографа: проекция весов на [0, 1], повышение epsilon при достижении
// целевого BER и настройка шага по сменам знаков градиента. Методы train и select
// можно вызвать отдельно: select перебирает все двоичные дополнения дробных весов.
#pragma once

#include "trainable_density_evolution.hpp"
#include <random>
#include <utility>

namespace bec_opt {

class GradientOptimizer {
public:
    struct Options {
        int iterations = 50;
        double epsilon_start = 0.55, epsilon_max = 0.56, epsilon_step = 0.005;
        double target_ber = 1e-8, learning_rate = 0.001;
        int max_epochs = 4000, patience = 1000;
    };
    struct Training {
        Weights weights;
        double epsilon;
    };
    struct Epoch {
        double epsilon, learning_rate, mean_erasure;
        std::size_t fractional;
    };
    struct Selection {
        BinaryMatrix binary;
        double log_ber;
    };

    GradientOptimizer() : GradientOptimizer(Options{}) {}
    explicit GradientOptimizer(Options options) : options_(options)
    {
        if (!(options.epsilon_start > 0 && options.epsilon_start <= options.epsilon_max &&
              options.epsilon_max <= 1 && options.epsilon_step > 0 && options.epsilon_step <= 1 &&
              options.epsilon_max + options.epsilon_step > options.epsilon_max))
            throw std::invalid_argument("Invalid channel schedule");
        if (options.iterations < 1 || options.max_epochs < 1 || options.patience < 1 ||
            !(options.target_ber > 0 && options.target_ber < 0.5 && options.learning_rate > 0 &&
              std::isfinite(options.learning_rate)))
            throw std::invalid_argument("Invalid gradient optimizer options");
    }

    static Weights initial_weights(int rows = 5, int cols = 10, unsigned seed = 1)
    {
        if (rows < 1 || cols < 1) throw std::invalid_argument("Invalid matrix dimensions");
        std::mt19937 rng(seed);
        std::normal_distribution<double> normal(0.5, 0.1);
        Weights weights(rows, std::vector<double>(cols));
        for (auto& row : weights)
            for (double& value : row) value = std::clamp(normal(rng), 0.0, 1.0);
        return weights;
    }

    Training train(Weights weights, std::vector<Epoch>* history = nullptr,
                   const BinaryMatrix* required_edges = nullptr) const
    {
        validate_weights(weights);
        if (required_edges) {
            if (required_edges->size() != weights.size())
                throw std::invalid_argument("Invalid edge mask height");
            for (std::size_t i = 0; i < weights.size(); ++i) {
                if ((*required_edges)[i].size() != weights[i].size())
                    throw std::invalid_argument("Invalid edge mask width");
                for (std::size_t j = 0; j < weights[i].size(); ++j)
                    if ((*required_edges)[i][j]) weights[i][j] = 1;
            }
        }
        double epsilon = options_.epsilon_start, rate = options_.learning_rate;
        double best_entropy = std::numeric_limits<double>::infinity();
        int stale = 0;
        Weights previous;
        for (int epoch = 0; epoch < options_.max_epochs;) {
            const double trial_rate = rate;
            auto trial = weights;
            if (!previous.empty()) {
                for (std::size_t i = 0; i < trial.size(); ++i)
                    for (std::size_t j = 0; j < trial[i].size(); ++j)
                        trial[i][j] = std::clamp(weights[i][j] - rate * previous[i][j], 0.0, 1.0);
            }
            auto evaluation = TrainableDensityEvolution(epsilon, options_.iterations).evaluate(trial);
            if (evaluation.mean_erasure * 0.5 <= options_.target_ber && epsilon < options_.epsilon_max) {
                weights = std::move(trial);
                epsilon = std::min(epsilon + options_.epsilon_step, options_.epsilon_max);
                previous.clear();
                rate = options_.learning_rate;
                continue;
            }
            if (evaluation.mean_erasure < std::numeric_limits<double>::min()) {
                if (history) history->push_back({epsilon, trial_rate, evaluation.mean_erasure, count_fractional(trial)});
                return {std::move(trial), epsilon};
            }

            auto& gradient = evaluation.log_gradient;
            if (required_edges)
                for (std::size_t i = 0; i < gradient.size(); ++i)
                    for (std::size_t j = 0; j < gradient[i].size(); ++j)
                        if ((*required_edges)[i][j]) gradient[i][j] = 0;
            if (!previous.empty()) {
                std::size_t changes = 0;
                for (std::size_t i = 0; i < gradient.size(); ++i)
                    for (std::size_t j = 0; j < gradient[i].size(); ++j)
                        changes += sign(previous[i][j]) != sign(gradient[i][j]);
                if (changes > 6 && rate > options_.learning_rate) {
                    rate = options_.learning_rate;
                    continue;
                }
                if (changes > 3) rate = std::max(options_.learning_rate, 0.5 * rate);
                if (changes == 0) rate *= 1.1;
            }

            bool at_boundary = true;
            double entropy = 0;
            for (std::size_t i = 0; i < trial.size(); ++i) {
                for (std::size_t j = 0; j < trial[i].size(); ++j) {
                    const double w = trial[i][j];
                    if (required_edges && (*required_edges)[i][j]) continue;
                    if (w > 0 && w < 1)
                        entropy -= w * std::log2(w) + (1 - w) * std::log1p(-w) / std::log(2.0);
                    if ((1 - 2 * w) * sign(gradient[i][j]) != 1) at_boundary = false;
                }
            }
            if (history) history->push_back({epsilon, trial_rate, evaluation.mean_erasure, count_fractional(trial)});
            weights = std::move(trial);
            previous = std::move(evaluation.log_gradient);
            ++epoch;
            if (at_boundary) break;
            if (entropy < best_entropy) {
                best_entropy = entropy;
                stale = 0;
            } else if (++stale >= options_.patience) {
                break;
            }
        }
        return {std::move(weights), epsilon};
    }

    static Selection select(const Weights& weights, double epsilon, int iterations,
                            std::size_t max_candidates = 0)
    {
        validate_weights(weights);
        const TrainableDensityEvolution objective(epsilon, iterations);
        BinaryMatrix matrix(weights.size(), std::vector<int>(weights.front().size()));
        std::vector<std::pair<std::size_t, std::size_t>> fractional;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            for (std::size_t j = 0; j < weights[i].size(); ++j) {
                matrix[i][j] = weights[i][j] == 1;
                if (weights[i][j] > 0 && weights[i][j] < 1) fractional.emplace_back(i, j);
            }
        }
        if (max_candidates && (fractional.size() >= std::numeric_limits<std::size_t>::digits ||
                               (std::size_t{1} << fractional.size()) > max_candidates))
            throw std::length_error("Binary enumeration exceeds max_candidates");

        Selection best{matrix, objective.binary_log_ber(matrix)};
        // Перебор в лексикографическом порядке без ограничения числа битов машинным словом.
        while (true) {
            auto pos = fractional.rbegin();
            while (pos != fractional.rend() && matrix[pos->first][pos->second]) {
                matrix[pos->first][pos->second] = 0;
                ++pos;
            }
            if (pos == fractional.rend()) return best;
            matrix[pos->first][pos->second] = 1;
            const double score = objective.binary_log_ber(matrix);
            if (score < best.log_ber) best = {matrix, score};
        }
    }

    Selection optimize(const Weights& initial, std::size_t max_candidates = 0) const
    {
        const auto trained = train(initial);
        return select(trained.weights, trained.epsilon, options_.iterations, max_candidates);
    }

private:
    Options options_;
    static std::size_t count_fractional(const Weights& weights)
    {
        std::size_t count = 0;
        for (const auto& row : weights)
            count += std::count_if(row.begin(), row.end(), [](double w) { return w > 0 && w < 1; });
        return count;
    }

    static int sign(double value) { return (value > 0) - (value < 0); }
};

} // namespace bec_opt
