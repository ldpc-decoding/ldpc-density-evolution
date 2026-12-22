// Генератор PEG. При добавлении ребра BFS находит самую удалённую проверку.
// При равном расстоянии выбирается меньшая степень, затем меньший индекс строки.
#pragma once

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bec_opt {

class PegGenerator {
public:
    PegGenerator(int rows = 5, int cols = 10, int degree = 3)
        : rows_(rows), cols_(cols), degree_(degree)
    {
        if (cols < 1 || degree < 1 || degree > rows)
            throw std::invalid_argument("Expected cols >= 1 and 1 <= degree <= rows");
    }

    std::vector<std::vector<int>> build() const
    {
        Adjacency checks(rows_), bits(cols_);
        Adjacency matrix(rows_, std::vector<int>(cols_));
        for (int bit = 0; bit < cols_; ++bit) {
            for (int edge = 0; edge < degree_; ++edge) {
                const int row = choose_check(bit, bits, checks);
                bits[bit].push_back(row);
                checks[row].push_back(bit);
                matrix[row][bit] = 1;
            }
        }
        return matrix;
    }

private:
    using Adjacency = std::vector<std::vector<int>>;
    int rows_, cols_, degree_;

    int choose_check(int start, const Adjacency& bits, const Adjacency& checks) const
    {
        const int unreached = std::numeric_limits<int>::max();
        std::vector<int> distance(rows_, unreached);
        if (!bits[start].empty()) {
            std::vector<bool> seen(cols_, false);
            std::queue<std::pair<int, int>> queue;
            queue.emplace(start, 0);
            seen[start] = true;
            while (!queue.empty()) {
                auto [bit, depth] = queue.front();
                queue.pop();
                for (int row : bits[bit]) {
                    if (distance[row] != unreached) continue;
                    distance[row] = depth;
                    for (int other : checks[row]) {
                        if (!seen[other]) {
                            seen[other] = true;
                            queue.emplace(other, depth + 1);
                        }
                    }
                }
            }
        }
        int best = 0;
        for (int row = 1; row < rows_; ++row) {
            if (distance[row] > distance[best] ||
                (distance[row] == distance[best] && checks[row].size() < checks[best].size()))
                best = row;
        }
        return best;
    }
};

} // namespace bec_opt
