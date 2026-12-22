/*
 * LDPC-декодер для двоичного канала со стираниями (BEC).
 *
 * Вход — бинарная матрица H и принятое слово из 0, 1 и -1 (стирание).
 * Каждая строка H задаёт проверку: XOR битов в столбцах с единицами равен
 * нулю. Поэтому при единственном стирании в строке значение стёртого бита
 * равно XOR всех остальных битов этой строки.
 *
 * Единица в H задаёт ребро графа Таннера между битом и проверкой. Сначала
 * по каждому ребру бит отправляет проверке своё значение из канала. Затем
 * декодер синхронно выполняет два шага в каждой итерации.
 *
 * 1. Проверка → бит. Проверка отправляет XOR остальных входящих значений.
 *    Если среди них есть стирание, ответом будет -1.
 * 2. Бит → проверка. Бит объединяет значение канала и ответы проверок.
 *    Любое известное значение определяет оценку бита. Для сообщения каждой
 *    проверке бит исключает её собственный ответ.
 *
 * Пример: строки H задают равенства x0 = x1 и x1 = x2. Первая итерация
 * восстанавливает x1 по x0. Вторая использует полученное значение для x2.
 *
 *     Decoder decoder({{1, 1, 0}, {0, 1, 1}});
 *     decoder.decode({1, -1, -1}, 1);  // {1, 1, -1}
 *     decoder.decode({1, -1, -1});     // {1, 1, 1}
 *
 * Декодер возвращает новое слово, когда все биты известны, сообщения
 * перестали меняться или исчерпан лимит итераций. Оставшиеся стирания
 * сохраняют значение -1. При нулевом лимите проверяется только чётность
 * полностью известных строк. Ошибки входных данных и обнаруженные
 * противоречия приводят к исключению std::invalid_argument.
 */

#ifndef LDPC_BEC_DECODER_INCLUDED
#define LDPC_BEC_DECODER_INCLUDED

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

class Decoder {
public:
    static constexpr int ERASURE = -1;

    explicit Decoder(const std::vector<std::vector<int>>& H)
    {
        if (H.empty() || H.front().empty()) {
            throw std::invalid_argument("H must be a nonempty matrix");
        }
        num_bits_ = H.front().size();
        num_checks_ = H.size();
        for (std::size_t check = 0; check < num_checks_; ++check) {
            const auto& row = H[check];
            if (row.size() != num_bits_) {
                throw std::invalid_argument("All rows of H must have the same length");
            }
            for (std::size_t bit = 0; bit < num_bits_; ++bit) {
                if (row[bit] == 1) {
                    edges_.push_back({check, bit});
                } else if (row[bit] != 0) {
                    throw std::invalid_argument("H must contain only 0 and 1");
                }
            }
        }
    }

    std::vector<int> decode(const std::vector<int>& received, int max_iterations = 50) const
    {
        validate_input(received, max_iterations);
        std::vector<int> decoded = received;
        std::vector<int> bit_to_check(edges_.size());
        std::vector<int> check_to_bit(edges_.size());
        std::vector<CheckTotals> totals(num_checks_);
        std::vector<std::size_t> known_count(num_bits_);

        for (std::size_t i = 0; i < edges_.size(); ++i) {
            bit_to_check[i] = received[edges_[i].bit];
        }
        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            update_checks(bit_to_check, totals, check_to_bit);
            decide_bits(received, check_to_bit, decoded, known_count);
            if (std::find(decoded.begin(), decoded.end(), ERASURE) == decoded.end()) {
                break;
            }
            if (!update_bit_messages(decoded, known_count, check_to_bit, bit_to_check)) {
                break;
            }
        }

        verify_parity(decoded, totals);
        return decoded;
    }

private:
    struct Edge {
        std::size_t check;
        std::size_t bit;
    };

    struct CheckTotals {
        std::size_t erasures = 0;
        int parity = 0;

        void add(int value)
        {
            if (value == ERASURE) {
                ++erasures;
            } else {
                parity ^= value;
            }
        }

        int message_to_bit(int incoming) const
        {
            const auto other_erasures = erasures - (incoming == ERASURE);
            const int other_parity = parity ^ (incoming == 1);
            return other_erasures == 0 ? other_parity : ERASURE;
        }
    };

    void validate_input(const std::vector<int>& received, int max_iterations) const
    {
        if (received.size() != num_bits_) {
            throw std::invalid_argument("Received word must have one value per column of H");
        }
        if (max_iterations < 0) {
            throw std::invalid_argument("Maximum number of iterations must be nonnegative");
        }
        for (int value : received) {
            if (value != ERASURE && value != 0 && value != 1) {
                throw std::invalid_argument("Received word must contain only 0, 1 and -1");
            }
        }
    }

    void update_checks(const std::vector<int>& bit_to_check, std::vector<CheckTotals>& totals,
                       std::vector<int>& check_to_bit) const
    {
        std::fill(totals.begin(), totals.end(), CheckTotals{});
        for (std::size_t i = 0; i < edges_.size(); ++i) {
            totals[edges_[i].check].add(bit_to_check[i]);
        }
        for (std::size_t i = 0; i < edges_.size(); ++i) {
            check_to_bit[i] = totals[edges_[i].check].message_to_bit(bit_to_check[i]);
        }
    }

    void decide_bits(const std::vector<int>& received, const std::vector<int>& check_to_bit,
                     std::vector<int>& decoded, std::vector<std::size_t>& known_count) const
    {
        decoded = received;
        for (std::size_t bit = 0; bit < num_bits_; ++bit) {
            known_count[bit] = received[bit] != ERASURE;
        }
        for (std::size_t i = 0; i < edges_.size(); ++i) {
            const int message = check_to_bit[i];
            if (message == ERASURE) {
                continue;
            }
            const auto bit = edges_[i].bit;
            if (decoded[bit] != ERASURE && decoded[bit] != message) {
                throw std::invalid_argument("Conflicting values for the same bit");
            }
            decoded[bit] = message;
            ++known_count[bit];
        }
    }

    bool update_bit_messages(const std::vector<int>& decoded,
                             const std::vector<std::size_t>& known_count,
                             const std::vector<int>& check_to_bit,
                             std::vector<int>& bit_to_check) const
    {
        bool changed = false;
        for (std::size_t i = 0; i < edges_.size(); ++i) {
            const auto bit = edges_[i].bit;
            // Из числа известных источников исключаем проверку-получателя.
            const auto other_known = known_count[bit] - (check_to_bit[i] != ERASURE);
            const int outgoing = other_known > 0 ? decoded[bit] : ERASURE;
            if (bit_to_check[i] != outgoing) {
                bit_to_check[i] = outgoing;
                changed = true;
            }
        }
        return changed;
    }

    void verify_parity(const std::vector<int>& decoded, std::vector<CheckTotals>& totals) const
    {
        std::fill(totals.begin(), totals.end(), CheckTotals{});
        for (const Edge& edge : edges_) {
            totals[edge.check].add(decoded[edge.bit]);
        }
        for (const auto& check : totals) {
            if (check.erasures == 0 && check.parity != 0) {
                throw std::invalid_argument("Known bits violate a parity check");
            }
        }
    }

    std::size_t num_bits_;
    std::size_t num_checks_;
    std::vector<Edge> edges_;
};

#endif
