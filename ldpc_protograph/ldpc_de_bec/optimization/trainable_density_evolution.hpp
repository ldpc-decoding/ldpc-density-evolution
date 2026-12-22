// Эволюция плотности на BEC. Два прохода по соседям вычисляют сообщения для
// всех рёбер за O(rows * cols) на итерацию. Обратный проход даёт градиент
// log(среднего стирания) по всем весам. Двоичные матрицы оцениваются в логарифмах.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bec_opt {

using Weights = std::vector<std::vector<double>>;
using BinaryMatrix = std::vector<std::vector<int>>;

inline void validate_weights(const Weights& weights)
{
    if (weights.empty() || weights.front().empty())
        throw std::invalid_argument("Expected a nonempty matrix");
    for (const auto& row : weights) {
        if (row.size() != weights.front().size())
            throw std::invalid_argument("Expected a rectangular matrix");
        for (double v : row)
            if (!(v >= 0 && v <= 1)) throw std::invalid_argument("Weight outside [0, 1]");
    }
}

inline Weights as_weights(const BinaryMatrix& matrix)
{
    Weights result;
    for (const auto& row : matrix) result.emplace_back(row.begin(), row.end());
    return result;
}

namespace detail {

struct Probability {
    using Scalar = double;
    double number(double a) const { return a; }
    double product(double a, double b) const { return a * b; }
    double unite(double a, double b) const { return a + (1 - a) * b; }
    double factor(double w, double b) const { return (1 - w) + w * b; }
};

inline double log_add(double a, double b)
{
    if (a < b) std::swap(a, b);
    if (std::isinf(a)) return a;
    return a + std::log1p(std::exp(b - a));
}

struct LogProbability {
    using Scalar = double;
    double number(double a) const { return std::log(a); }
    double product(double a, double b) const { return a + b; }
    double factor(double log_weight, double b) const { return log_weight == 0 ? b : 0.0; }
    double unite(double a, double b) const
    {
        if (a < b) std::swap(a, b);
        if (std::isinf(b) || a == 0) return a;
        if (a > -0.69) return std::log1p(-std::expm1(a) * std::expm1(b));
        return a + std::log1p(std::exp(b - a) * -std::expm1(a));
    }
};

// Запись содержит два локальных производных множителя и индексы аргументов.
// Узлы создаются по порядку вычисления, поэтому градиент проходит ленту ровно один раз.
class DerivativeTape {
    struct Node {
        double value, da, db;
        std::size_t a, b;
    };
    std::vector<Node> nodes_;
    static constexpr auto leaf = std::numeric_limits<std::size_t>::max();

public:
    using Scalar = std::size_t;
    DerivativeTape(std::size_t entries, int iterations)
    {
        // На один вес приходится не более восьми операций за итерацию.
        const auto operations = 1 + 8 * static_cast<std::size_t>(iterations);
        if (entries > (nodes_.max_size() - 3) / operations)
            throw std::length_error("Gradient calculation exceeds available index range");
        nodes_.reserve(entries * operations + 3);
    }

    Scalar number(double value)
    {
        nodes_.push_back({value, 0, 0, leaf, leaf});
        return nodes_.size() - 1;
    }
    double value(Scalar n) const { return nodes_[n].value; }
    Scalar product(Scalar a, Scalar b)
    {
        return record(value(a) * value(b), a, b, value(b), value(a));
    }
    Scalar unite(Scalar a, Scalar b)
    {
        return record(value(a) + (1 - value(a)) * value(b), a, b, 1 - value(b), 1 - value(a));
    }
    Scalar factor(Scalar w, Scalar b)
    {
        return record((1 - value(w)) + value(w) * value(b), w, b, value(b) - 1, value(w));
    }
    std::vector<double> reverse(const std::vector<Scalar>& outputs, double seed) const
    {
        std::vector<double> grad(nodes_.size(), 0.0);
        for (auto out : outputs) grad[out] += seed;
        for (std::size_t i = nodes_.size(); i-- > 0;) {
            const auto& node = nodes_[i];
            if (node.a != leaf) {
                grad[node.a] += grad[i] * node.da;
                grad[node.b] += grad[i] * node.db;
            }
        }
        return grad;
    }

private:
    Scalar record(double v, Scalar a, Scalar b, double da, double db)
    {
        nodes_.push_back({v, da, db, a, b});
        return nodes_.size() - 1;
    }
};

} // namespace detail

class TrainableDensityEvolution {
public:
    struct Evaluation {
        double mean_erasure;
        Weights log_gradient;
    };

    TrainableDensityEvolution(double epsilon, int iterations)
        : epsilon_(epsilon), iterations_(iterations)
    {
        if (!(epsilon >= 0 && epsilon <= 1) || iterations < 0)
            throw std::invalid_argument("Invalid epsilon or iteration count");
    }

    std::vector<double> symbol_erasure(const Weights& weights) const
    {
        validate_weights(weights);
        detail::Probability ops;
        return propagate(weights, ops);
    }

    Evaluation evaluate(const Weights& weights) const
    {
        validate_weights(weights);
        detail::DerivativeTape tape(weights.size() * weights.front().size(), iterations_);
        std::vector<std::vector<std::size_t>> ids(weights.size());
        for (std::size_t i = 0; i < weights.size(); ++i)
            for (double w : weights[i]) ids[i].push_back(tape.number(w));
        const auto output = propagate(ids, tape);
        double mean = 0;
        for (auto id : output) mean += tape.value(id);
        mean /= output.size();
        Weights gradient(weights.size(), std::vector<double>(output.size()));
        if (mean >= std::numeric_limits<double>::min()) {
            const auto grad = tape.reverse(output, (1.0 / output.size()) / mean);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                for (std::size_t j = 0; j < ids[i].size(); ++j) {
                    gradient[i][j] = grad[ids[i][j]];
                    if (!std::isfinite(gradient[i][j])) throw std::overflow_error("Nonfinite gradient");
                }
            }
        }
        return {mean, std::move(gradient)};
    }

    double binary_log_ber(const BinaryMatrix& matrix) const
    {
        auto logs = as_weights(matrix);
        validate_weights(logs);
        detail::LogProbability ops;
        for (auto& row : logs) {
            for (auto& bit : row) bit = ops.number(bit);
        }
        const auto symbols = propagate(logs, ops);
        double total = -std::numeric_limits<double>::infinity();
        for (double p : symbols) total = detail::log_add(total, p);
        return total - std::log(2.0 * symbols.size());
    }

private:
    double epsilon_;
    int iterations_;

    template<class Ops>
    std::vector<typename Ops::Scalar> propagate(
        const std::vector<std::vector<typename Ops::Scalar>>& weights, Ops& ops) const
    {
        using Scalar = typename Ops::Scalar;
        const auto rows = weights.size(), cols = weights.front().size();
        const Scalar channel = ops.number(epsilon_), zero = ops.number(0), one = ops.number(1);
        std::vector<Scalar> symbols(cols, channel), incoming(cols);
        std::vector<std::vector<Scalar>> outgoing(rows, symbols), factors(rows, symbols);
        for (int step = 0; step < iterations_; ++step) {
            for (std::size_t i = 0; i < rows; ++i) {
                Scalar left = zero, right = zero;
                for (std::size_t j = 0; j < cols; ++j) {
                    incoming[j] = ops.product(weights[i][j], outgoing[i][j]);
                    factors[i][j] = left;
                    left = ops.unite(left, incoming[j]);
                }
                for (std::size_t j = cols; j-- > 0;) {
                    auto check = ops.unite(factors[i][j], right);
                    factors[i][j] = ops.factor(weights[i][j], check);
                    right = ops.unite(incoming[j], right);
                }
            }
            for (std::size_t j = 0; j < cols; ++j) {
                Scalar above = channel, below = one;
                for (std::size_t i = 0; i < rows; ++i) {
                    outgoing[i][j] = above;
                    above = ops.product(above, factors[i][j]);
                }
                symbols[j] = above;
                if (step + 1 == iterations_) continue;
                for (std::size_t i = rows; i-- > 0;) {
                    outgoing[i][j] = ops.product(outgoing[i][j], below);
                    below = ops.product(factors[i][j], below);
                }
            }
        }
        return symbols;
    }
};

} // namespace bec_opt
