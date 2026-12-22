// Матрицы Staircase и Triangle из RFC 5170. Генератор Park–Miller и порядок
// выборок совпадают с Python. Каждый вызов начинает последовательность с seed.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace bec_opt {

class Rfc5170Generator {
    using Matrix = std::vector<std::vector<int>>;

public:
    Rfc5170Generator(int k = 5, int n = 10, int n1 = 3, int seed = 1)
        : k_(k), n_(n), n1_(n1), seed_(seed)
    {
        if (k < 2 || n < k || n1 < 3 || n1 > 10 || n - k < n1)
            throw std::invalid_argument("Invalid RFC 5170 dimensions");
        if (seed < 1 || seed >= 2147483647)
            throw std::invalid_argument("Invalid Park-Miller seed");
    }

    Matrix staircase() const
    {
        Random random{seed_};
        return build_staircase(random);
    }

    Matrix triangle() const
    {
        Random random{seed_};
        Matrix matrix = build_staircase(random);
        for (int row = 2; row < n_ - k_; ++row) {
            int col = row - 1;
            for (int added = 0; added < col; ++added) {
                col = static_cast<int>(random.draw(col));
                matrix[row][k_ + col] = 1;
            }
        }
        return matrix;
    }

private:
    struct Random {
        std::int64_t state;
        std::size_t draw(std::size_t limit)
        {
            state = (16807 * state) % 2147483647;
            return static_cast<std::size_t>(static_cast<double>(limit) * state / 2147483647);
        }
    };
    int k_, n_, n1_, seed_;

    Matrix build_staircase(Random& random) const
    {
        const int checks = n_ - k_;
        Matrix matrix(checks, std::vector<int>(n_));
        std::vector<int> pool(static_cast<std::size_t>(n1_) * k_);
        for (std::size_t i = 0; i < pool.size(); ++i) pool[i] = static_cast<int>(i % checks);
        std::size_t first = 0;
        for (int col = 0; col < k_; ++col) {
            for (int edge = 0; edge < n1_; ++edge) {
                int row;
                if (std::any_of(pool.begin() + first, pool.end(),
                                [&](int r) { return !matrix[r][col]; })) {
                    std::size_t slot;
                    do {
                        slot = first + random.draw(pool.size() - first);
                        row = pool[slot];
                    } while (matrix[row][col]);
                    pool[slot] = pool[first++];
                } else {
                    do { row = static_cast<int>(random.draw(checks)); } while (matrix[row][col]);
                }
                matrix[row][col] = 1;
            }
        }
        for (int row = 0; row < checks; ++row) {
            auto& bits = matrix[row];
            int degree = std::accumulate(bits.begin(), bits.begin() + k_, 0);
            while (degree < 2) {
                const auto col = random.draw(k_);
                if (!bits[col]) {
                    bits[col] = 1;
                    ++degree;
                }
            }
            bits[k_ + row] = 1;
            if (row > 0) bits[k_ + row - 1] = 1;
        }
        return matrix;
    }
};

} // namespace bec_opt
