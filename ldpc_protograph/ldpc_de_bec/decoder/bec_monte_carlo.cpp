/*
 * Моделирование декодеров в двоичном канале со стираниями (C++17).
 * В каждом испытании канал стирает биты независимо с вероятностью epsilon.
 * Результат содержит число и долю оставшихся стираний и неверных битов.
 *
 * Вызов из другого файла:
 *   #define BEC_MONTE_CARLO_NO_MAIN
 *   #include "bec_monte_carlo.cpp"
 *
 *   auto result = bec::simulate("Decoder_A", {{1, 1, 0}, {0, 1, 1}}, 0.2, 1000);
 *
 * По умолчанию Decoder выполняет до 50 раундов, Decoder_A работает до остановки.
 * Для Decoder_A явный лимит задаёт число восстанавливаемых битов на слово.
 * Для подключения нового алгоритма добавь его класс и имя в select_decoder.
 * Для консольного запуска: bec_monte_carlo --decoder Decoder_A [--curve].
 */
#ifndef LDPC_BEC_MONTE_CARLO_INCLUDED
#define LDPC_BEC_MONTE_CARLO_INCLUDED

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Decoder.cpp"
#include "Decoder_A.cpp"

namespace bec {

using Word = std::vector<int>;
using Matrix = std::vector<Word>;
using Decode = std::function<Word(const Word&)>;

template <class Algorithm>
Decode make_decoder(const Matrix& H, int iterations)
{
    return [decoder = Algorithm(H), iterations](const Word& received) mutable {
        return decoder.decode(received, iterations);
    };
}

template <class Algorithm>
Decode make_decoder(const Matrix& H, std::optional<int> iterations)
{
    if (iterations) {
        return make_decoder<Algorithm>(H, *iterations);
    }
    return [decoder = Algorithm(H)](const Word& received) mutable {
        return decoder.decode(received);
    };
}

inline Decode select_decoder(const std::string& name, const Matrix& H,
                             std::optional<int> iterations = std::nullopt)
{
    if (iterations && *iterations < 0) {
        throw std::invalid_argument("Maximum number of iterations must be nonnegative");
    }
    if (name == "Decoder") {
        return make_decoder<Decoder>(H, iterations);
    }
    if (name == "Decoder_A") {
        return make_decoder<Decoder_A>(H, iterations);
    }
    throw std::invalid_argument("Unknown decoder: " + name);
}

// В каждом испытании run стирает биты кодового слова с вероятностью epsilon.
// decode(received) возвращает слово той же длины из 0, 1 и -1 (стирание).
// Для сравнения алгоритмов создай для каждого объект с тем же словом и seed.
// Повторный вызов run на одном объекте продолжает последовательность испытаний.
class MonteCarlo {
public:
    struct Result {
        std::uint64_t remaining_erasures;
        std::uint64_t wrong_bits;
        double erasure_rate;
        double wrong_bit_rate;
    };

    explicit MonteCarlo(std::vector<int> codeword, unsigned int seed = 42)
        : codeword_(std::move(codeword)), rng_(seed)
    {
        if (codeword_.empty() || !std::all_of(codeword_.begin(), codeword_.end(),
                [](int bit) { return bit == 0 || bit == 1; })) {
            throw std::invalid_argument("Expected a nonempty binary codeword");
        }
    }

    template <class Decode>
    Result run(Decode&& decode, double epsilon, int trials = 1000)
    {
        if (!(epsilon >= 0 && epsilon <= 1) || trials <= 0) {
            throw std::invalid_argument("Expected epsilon in [0, 1] and positive trials");
        }
        std::bernoulli_distribution erased(epsilon);
        std::vector<int> received(codeword_.size());
        std::uint64_t remaining = 0;
        std::uint64_t wrong = 0;
        for (int trial = 0; trial < trials; ++trial) {
            for (std::size_t i = 0; i < codeword_.size(); ++i) {
                received[i] = erased(rng_) ? -1 : codeword_[i];
            }
            const auto& decoded = decode(std::as_const(received));
            if (decoded.size() != codeword_.size()) {
                throw std::invalid_argument("Decoder output length must match the codeword");
            }
            for (std::size_t i = 0; i < decoded.size(); ++i) {
                const auto bit = decoded[i];
                if (bit == -1) {
                    ++remaining;
                } else if (bit == 0 || bit == 1) {
                    wrong += bit != codeword_[i];
                } else {
                    throw std::invalid_argument("Decoder output must contain only 0, 1 and -1");
                }
            }
        }
        const double total = static_cast<double>(codeword_.size()) * trials;
        return {remaining, wrong, remaining / total, wrong / total};
    }

private:
    std::vector<int> codeword_;
    std::mt19937 rng_;
};

// Передаём нулевое кодовое слово. Равный seed воспроизводит расположение стираний.
inline MonteCarlo::Result simulate(const std::string& name, const Matrix& H, double epsilon,
                                   int trials = 1000, std::optional<int> max_iterations = std::nullopt,
                                   unsigned int seed = 42)
{
    if (H.empty() || H.front().empty()) {
        throw std::invalid_argument("H must be a nonempty matrix");
    }
    auto decode = select_decoder(name, H, max_iterations);
    MonteCarlo experiment(Word(H.front().size(), 0), seed);
    return experiment.run(decode, epsilon, trials);
}

} // namespace bec

#ifndef BEC_MONTE_CARLO_NO_MAIN
int main(int argc, char** argv) try
{
    bool output_curve = false;
    std::string decoder_name = "Decoder";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--curve") {
            output_curve = true;
        } else if (arg == "--decoder" && i + 1 < argc) {
            decoder_name = argv[++i];
        } else {
            std::cerr << "Usage: bec_monte_carlo [--decoder NAME] [--curve]\n";
            return 1;
        }
    }
    std::size_t rows, columns;
    int iterations, trials;
    unsigned int seed;
    if (!(std::cin >> rows >> columns >> iterations >> trials >> seed) ||
        rows == 0 || columns == 0 || iterations < 0 || trials <= 0) {
        std::cerr << "Invalid experiment settings\n";
        return 1;
    }

    std::vector<std::vector<int>> H(rows, std::vector<int>(columns));
    for (auto& row : H) {
        for (int& value : row) {
            if (!(std::cin >> value)) {
                std::cerr << "Incomplete matrix\n";
                return 1;
            }
        }
    }

    const auto decode = bec::select_decoder(decoder_name, H, iterations);
    bec::MonteCarlo experiment(std::vector<int>(columns, 0), seed);
    if (output_curve) {
        std::cout << "# epsilon trials remaining_erasures mean_erasure\n" << std::setprecision(17);
    }
    double epsilon;
    while (std::cin >> epsilon) {
        if (!(epsilon >= 0 && epsilon <= 1)) {
            std::cerr << "Invalid erasure probability\n";
            return 1;
        }
        const auto result = experiment.run(decode, epsilon, trials);
        if (output_curve) {
            std::cout << epsilon << ' ' << trials << ' ' << result.remaining_erasures
                      << ' ' << result.erasure_rate << '\n';
        } else {
            std::cout << result.remaining_erasures << '\n';
        }
    }
    return std::cin.eof() ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
#endif
#endif
