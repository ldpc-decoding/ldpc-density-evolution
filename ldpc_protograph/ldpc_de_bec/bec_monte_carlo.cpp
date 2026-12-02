#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "Decoder.cpp"

int main()
{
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

    const Decoder decoder(H);
    std::mt19937 rng(seed);
    std::vector<int> received(columns);
    double epsilon;
    while (std::cin >> epsilon) {
        if (!(epsilon >= 0 && epsilon <= 1)) {
            std::cerr << "Invalid erasure probability\n";
            return 1;
        }
        std::bernoulli_distribution erased(epsilon);
        std::uint64_t remaining = 0;
        for (int trial = 0; trial < trials; ++trial) {
            // Передаём нулевое слово. Канал независимо стирает каждый бит.
            for (int& bit : received) {
                bit = erased(rng) ? Decoder::ERASURE : 0;
            }
            const auto decoded = decoder.decode(received, iterations);
            remaining += std::count(decoded.begin(), decoded.end(), Decoder::ERASURE);
        }
        std::cout << remaining << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
