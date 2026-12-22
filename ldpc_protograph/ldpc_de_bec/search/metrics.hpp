#pragma once
#include "../optimization/optimize_protograph.hpp"
#include "../optimization/generate_peg.hpp"
#include <array>
#include <string>

namespace search {
using namespace bec_opt;
constexpr int rows = 5, cols = 10;
constexpr double tolerance = 1e-7;
using Matrix = BinaryMatrix;
using std::string;

// A compact, lossless identifier in the original row/column order.
inline string encode(const Matrix& h) {
    string bits;
    for (const auto& row : h)
        for (int bit : row) bits += char('0' + bit);
    return bits;
}

inline Matrix decode(const string& bits) {
    if (bits.size() != rows * cols || bits.find_first_not_of("01") != string::npos)
        throw std::runtime_error("Invalid matrix in checkpoint");
    Matrix h(rows, std::vector<int>(cols));
    for (int i = 0; i < rows * cols; ++i) h[i / cols][i % cols] = bits[i] - '0';
    return h;
}

// Sort columns for each row permutation. This preserves repeated columns.
inline string canonical(const Matrix& h) {
    std::array<int, rows> order{0,1,2,3,4};
    string best;
    do {
        string columns(cols, 0);
        for (int i : order)
            for (int j = 0; j < cols; ++j) columns[j] = 2 * columns[j] + h[i][j];
        std::sort(columns.begin(), columns.end());
        if (best.empty() || columns < best) best = columns;
    } while (std::next_permutation(order.begin(), order.end()));
    return best;
}

template<class Real>
struct Symbols {
    std::array<Real, cols> p;
    Real mean() const {
        return std::accumulate(p.begin(), p.end(), Real(0)) / cols;
    }
    Real fer(int lift) const {
        Real sum = 0;
        for (auto v : p) {
            if (v == 1) return 1;
            sum += std::log1p(-v);
        }
        return -std::expm1(sum * lift);
    }
};

// Fixed-size workspace for the inner loop of the threshold search.
// Union as a + (1-a)*b avoids cancellation when both erasures are tiny.
struct Graph {
    std::array<int, rows> checks{};
    std::array<int, cols> bits{};
    int edges = 0;
    explicit Graph(const Matrix& h) {
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                if (h[i][j]) {
                    checks[i] |= 1 << j;
                    bits[j] |= 1 << i;
                    ++edges;
                }
    }
    bool valid(int min_col, int min_row) const {
        for (int mask : bits) if (__builtin_popcount(mask) < min_col) return false;
        for (int mask : checks) if (__builtin_popcount(mask) < min_row) return false;
        int seen = 1, previous;
        do {
            previous = seen;
            for (int mask : bits) if (seen & mask) seen |= mask;
        } while (previous != seen);
        return seen == (1 << rows) - 1;
    }

    template<class Real>
    Symbols<Real> de(Real epsilon, int iterations, std::vector<Symbols<Real>>* trace = nullptr) const {
        Real outgoing[rows][cols], factors[rows][cols];
        Symbols<Real> result;
        result.p.fill(epsilon);
        for (auto& row : outgoing) std::fill_n(row, cols, epsilon);
        if (trace) trace->push_back(result);
        for (int t = 0; t < iterations; ++t) {
            for (int i = 0; i < rows; ++i) {
                Real left = 0, right = 0;
                for (int mask = checks[i]; mask; mask &= mask - 1) {
                    int j = __builtin_ctz(mask);
                    factors[i][j] = left;
                    left += (1-left) * outgoing[i][j];
                }
                for (unsigned mask = checks[i]; mask;) {
                    int j = 31 - __builtin_clz(mask);
                    mask ^= 1u << j;
                    auto& f = factors[i][j];
                    f += (1-f) * right;
                    right += (1-right) * outgoing[i][j];
                }
            }
            for (int j = 0; j < cols; ++j) {
                Real prefix = epsilon, suffix = 1;
                for (int mask = bits[j]; mask; mask &= mask - 1) {
                    int i = __builtin_ctz(mask);
                    outgoing[i][j] = prefix;
                    prefix *= factors[i][j];
                }
                result.p[j] = prefix;
                for (unsigned mask = bits[j]; mask;) {
                    int i = 31 - __builtin_clz(mask);
                    mask ^= 1u << i;
                    outgoing[i][j] *= suffix;
                    suffix *= factors[i][j];
                }
            }
            if (trace) trace->push_back(result);
        }
        return result;
    }

    template<class Real = double>
    Real threshold(int iterations, Real target, int lift = 0) const {
        Real lo = 0, hi = 1;
        while (hi - lo > tolerance) {
            Real mid = (lo + hi) / 2;
            auto symbols = de(mid, iterations);
            Real value = lift ? symbols.fer(lift) : symbols.mean();
            if (!(value >= 0 && value <= 1)) throw std::runtime_error("Invalid DE probability");
            if (value <= target) lo = mid;
            else hi = mid;
        }
        return lo;
    }
};

inline void self_check() {
    auto h = PegGenerator().build();
    Graph graph(h);
    auto weights = as_weights(h);
    std::reverse(h.begin(), h.end());
    for (auto& row : h) std::rotate(row.begin(), row.begin()+1, row.end());
    if (canonical(h) != canonical(PegGenerator().build())) throw std::runtime_error("Symmetry test");
    for (double eps : {0., 0.25, 0.41, 0.49, 1.}) {
        auto expected = TrainableDensityEvolution(eps, 50).symbol_erasure(weights);
        auto actual = graph.de(eps, 50);
        auto precise = graph.de<long double>(eps, 50);
        for (int j = 0; j < cols; ++j)
            if (!(std::abs(expected[j]-actual.p[j]) < 1e-12 &&
                  std::abs(precise.p[j]-actual.p[j]) < 1e-12))
                throw std::runtime_error("DE reference mismatch");
    }
    auto w = GradientOptimizer::initial_weights();
    TrainableDensityEvolution model(0.43, 6);
    auto gradient = model.evaluate(w).log_gradient;
    auto loss = [&] {
        auto p = model.symbol_erasure(w);
        return std::log(std::accumulate(p.begin(), p.end(), 0.) / cols);
    };
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            double saved = w[i][j];
            w[i][j] = saved + 1e-6;
            double above = loss();
            w[i][j] = saved - 1e-6;
            double below = loss();
            w[i][j] = saved;
            if (!(std::abs((above-below)/2e-6 - gradient[i][j]) < 1e-6))
                throw std::runtime_error("Gradient reference mismatch");
        }
}
} // namespace search
