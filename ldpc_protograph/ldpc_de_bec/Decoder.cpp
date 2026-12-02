// Декодирование двоичных кодов в канале со стираниями (BEC).

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

class Decoder {
public:
    static constexpr int ERASURE = -1;

    // Строка H задаёт проверку чётности, столбец соответствует биту.
    explicit Decoder(const std::vector<std::vector<int>>& H)
    {
        if (H.empty() || H.front().empty()) {
            throw std::invalid_argument("H must be a nonempty matrix");
        }
        num_checks_ = H.size();
        num_bits_ = H.front().size();

        for (std::size_t check = 0; check < num_checks_; ++check) {
            if (H[check].size() != num_bits_) {
                throw std::invalid_argument("All rows of H must have the same length");
            }
            for (std::size_t bit = 0; bit < num_bits_; ++bit) {
                const int value = H[check][bit];
                if (value != 0 && value != 1) {
                    throw std::invalid_argument("H must contain only 0 and 1");
                }
                if (value == 1) {
                    edges_.push_back({check, bit});
                }
            }
        }
    }

    // received содержит 0, 1 и ERASURE. Невосстановленные биты остаются ERASURE.
    // При противоречии с проверками выбрасывается std::invalid_argument.
    std::vector<int> decode(const std::vector<int>& received, int max_iterations = 50) const
    {
        if (received.size() != num_bits_) {
            throw std::invalid_argument("Received word must have one value per column of H");
        }
        for (int value : received) {
            if (value != 0 && value != 1 && value != ERASURE) {
                throw std::invalid_argument("Received word must contain only 0, 1 and -1");
            }
        }
        if (max_iterations < 0) {
            throw std::invalid_argument("Maximum number of iterations must be nonnegative");
        }

        std::vector<int> decoded = received;
        // Индекс сообщения совпадает с индексом ребра в edges_.
        std::vector<int> bit_to_check(edges_.size());
        std::vector<int> check_to_bit(edges_.size());
        std::vector<CheckInputs> check_inputs(num_checks_);
        std::vector<std::size_t> known_count(num_bits_);
        for (std::size_t i = 0; i < edges_.size(); ++i) {
            bit_to_check[i] = received[edges_[i].bit];
        }

        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            // Проверка → бит. Сначала учитываем все входящие сообщения.
            std::fill(check_inputs.begin(), check_inputs.end(), CheckInputs{});
            for (std::size_t i = 0; i < edges_.size(); ++i) {
                check_inputs[edges_[i].check].add(bit_to_check[i]);
            }
            for (std::size_t i = 0; i < edges_.size(); ++i) {
                const CheckInputs& inputs = check_inputs[edges_[i].check];
                // Исключаем сообщение целевого бита из числа стираний и из XOR.
                const auto other_erasures = inputs.erasures - (bit_to_check[i] == ERASURE);
                const int other_parity = inputs.parity ^ (bit_to_check[i] == 1);
                check_to_bit[i] = other_erasures == 0 ? other_parity : ERASURE;
            }

            // Оценка бита. Используем канал и все входящие сообщения проверок.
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
            if (std::find(decoded.begin(), decoded.end(), ERASURE) == decoded.end()) {
                break;
            }

            // Бит → проверка. Исключаем сообщение от проверки-получателя.
            bool messages_changed = false;
            for (std::size_t i = 0; i < edges_.size(); ++i) {
                const auto bit = edges_[i].bit;
                const auto other_known = known_count[bit] - (check_to_bit[i] != ERASURE);
                const int next_message = other_known > 0 ? decoded[bit] : ERASURE;
                messages_changed = messages_changed || bit_to_check[i] != next_message;
                bit_to_check[i] = next_message;
            }
            if (!messages_changed) {
                break;
            }
        }

        // Проверяем чётность в уравнениях, где уже известны все биты.
        std::fill(check_inputs.begin(), check_inputs.end(), CheckInputs{});
        for (const Edge& edge : edges_) {
            check_inputs[edge.check].add(decoded[edge.bit]);
        }
        for (const CheckInputs& inputs : check_inputs) {
            if (inputs.erasures == 0 && inputs.parity != 0) {
                throw std::invalid_argument("Known bits violate a parity check");
            }
        }
        return decoded;
    }

private:
    struct Edge {
        std::size_t check;
        std::size_t bit;
    };

    struct CheckInputs {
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
    };

    std::size_t num_checks_;
    std::size_t num_bits_;
    std::vector<Edge> edges_;
};
