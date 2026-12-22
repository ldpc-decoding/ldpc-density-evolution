/*
 * Последовательный декодер A для BEC с одной проверкой чётности на строку (τ = 1).
 *
 * В принятом слове 0 и 1 известны, а -1 обозначает стирание. На каждом шаге
 * берём первую строку H с ровно одним стиранием. XOR известных битов строки
 * даёт значение пропущенного бита. Сразу записываем его в общую копию слова
 * и обновляем только проверки, в которые входит этот бит.
 *
 * Один шаг восстанавливает один бит. По умолчанию декодируем, пока есть
 * подходящие строки. При остановке все оставшиеся стирания сохраняются.
 *
 *     Decoder_A decoder({{1, 1, 1, 0}, {0, 0, 1, 1}});
 *     decoder.decode({1, 0, -1, -1}, 1);  // {1, 0, 1, -1}
 *     decoder.decode({1, 0, -1, -1});     // {1, 0, 1, 1}
 */

#ifndef LDPC_BEC_DECODER_A_INCLUDED
#define LDPC_BEC_DECODER_A_INCLUDED

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

class Decoder_A {
public:
    static constexpr int ERASURE = -1;

    struct DecodeResult {
        std::vector<int> word;
        bool success;
        std::size_t iterations;
    };

    explicit Decoder_A(const std::vector<std::vector<int>>& H) : num_checks_(H.size())
    {
        if (H.empty() || H.front().empty()) {
            throw std::invalid_argument("H must be a nonempty matrix");
        }
        checks_by_bit_.resize(H.front().size());
        for (std::size_t row = 0; row < num_checks_; ++row) {
            if (H[row].size() != checks_by_bit_.size()) {
                throw std::invalid_argument("All rows of H must have the same length");
            }
            for (std::size_t bit = 0; bit < H[row].size(); ++bit) {
                if (H[row][bit] == 1) {
                    checks_by_bit_[bit].push_back(row);
                } else if (H[row][bit] != 0) {
                    throw std::invalid_argument("H must contain only 0 and 1");
                }
            }
        }
    }

    std::vector<int> decode(const std::vector<int>& received,
                            std::optional<int> max_iterations = std::nullopt) const
    {
        return decode_with_status(received, max_iterations).word;
    }

    DecodeResult decode_with_status(const std::vector<int>& received,
                                    std::optional<int> max_iterations = std::nullopt) const
    {
        if (max_iterations && *max_iterations < 0) {
            throw std::invalid_argument("Maximum number of iterations must be nonnegative");
        }
        const auto limit = max_iterations ? static_cast<std::size_t>(*max_iterations) : received.size();
        auto checks = initial_checks(received);
        auto word = received;

        // Минимальный номер строки воспроизводит поиск с начала H после каждого шага.
        std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> ready;
        for (std::size_t row = 0; row < num_checks_; ++row) {
            if (checks[row].missing == 1) {
                ready.push(row);
            }
        }

        std::size_t iterations = 0;
        while (!ready.empty() && iterations < limit) {
            const auto row = ready.top();
            ready.pop();
            if (checks[row].missing == 0) {
                continue;  // Другая строка уже восстановила этот бит.
            }

            const auto bit = checks[row].index_xor;
            const int value = checks[row].parity;
            word[bit] = value;
            ++iterations;
            for (const auto neighbor : checks_by_bit_[bit]) {
                auto& check = checks[neighbor];
                --check.missing;
                check.index_xor ^= bit;
                check.parity ^= value;
                if (check.missing == 1) {
                    ready.push(neighbor);
                }
            }
        }

        for (const auto& check : checks) {
            if (check.missing == 0 && check.parity != 0) {
                throw std::invalid_argument("Known bits violate a parity check");
            }
        }
        const bool success = std::find(word.begin(), word.end(), ERASURE) == word.end();
        return {std::move(word), success, iterations};
    }

private:
    struct Check {
        std::size_t missing = 0;
        // XOR индексов стираний даёт номер оставшегося бита, когда он один.
        std::size_t index_xor = 0;
        int parity = 0;
    };

    std::vector<Check> initial_checks(const std::vector<int>& word) const
    {
        if (word.size() != checks_by_bit_.size()) {
            throw std::invalid_argument("Received word must have one value per column of H");
        }
        std::vector<Check> checks(num_checks_);
        for (std::size_t bit = 0; bit < word.size(); ++bit) {
            if (word[bit] == ERASURE) {
                for (const auto row : checks_by_bit_[bit]) {
                    ++checks[row].missing;
                    checks[row].index_xor ^= bit;
                }
            } else if (word[bit] == 1) {
                for (const auto row : checks_by_bit_[bit]) {
                    checks[row].parity ^= 1;
                }
            } else if (word[bit] != 0) {
                throw std::invalid_argument("Received word must contain only 0, 1 and -1");
            }
        }
        return checks;
    }

    std::size_t num_checks_;
    std::vector<std::vector<std::size_t>> checks_by_bit_;
};

#endif
