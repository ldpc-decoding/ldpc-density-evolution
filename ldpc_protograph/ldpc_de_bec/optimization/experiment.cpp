// Вход для двух ноутбуков. Параметры и матрица поступают через stdin.
// Возвращаем log(BER) без округления малых вероятностей до нуля.
#include "basin_hooping.hpp"
#include "optimize_protograph.hpp"

#include <iomanip>
#include <iostream>
#include <string>

using namespace bec_opt;

template<class Matrix>
void write_matrix(const Matrix& matrix)
{
    for (const auto& row : matrix) {
        for (auto value : row) std::cout << value << ' ';
        std::cout << '\n';
    }
}

int main() try
{
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    std::cout << std::setprecision(17);
    std::string mode;
    int rows, cols, iterations;
    double epsilon;
    std::cin >> mode >> rows >> cols >> iterations >> epsilon;
    if (rows < 1 || cols < 1 || iterations < 1 || !(epsilon > 0 && epsilon <= 1))
        throw std::invalid_argument("Invalid matrix or channel settings");
    Weights weights(rows, std::vector<double>(cols));
    for (auto& row : weights)
        for (double& value : row) std::cin >> value;
    validate_weights(weights);

    if (mode == "train") {
        GradientOptimizer::Options options;
        options.iterations = iterations;
        options.epsilon_max = epsilon;
        std::cin >> options.learning_rate >> options.epsilon_start >> options.epsilon_step
                 >> options.target_ber >> options.max_epochs >> options.patience;
        std::vector<GradientOptimizer::Epoch> history;
        auto trained = GradientOptimizer(options).train(weights, &history);
        write_matrix(trained.weights);
        for (const auto& epoch : history)
            std::cout << epoch.epsilon << ' ' << epoch.learning_rate << ' '
                      << epoch.mean_erasure << ' ' << epoch.fractional << '\n';
    } else if (mode == "select") {
        std::size_t limit;
        std::cin >> limit;
        auto result = GradientOptimizer::select(weights, epsilon, iterations, limit);
        write_matrix(result.binary);
        std::cout << result.log_ber << '\n';
    } else if (mode == "basin") {
        BasinHoppingOptimizer::Options options;
        options.iterations = iterations;
        options.epsilon = epsilon;
        std::cin >> options.learning_rate >> options.rounds >> options.chains
                 >> options.adam_steps >> options.start_flips >> options.end_flips
                 >> options.start_temperature >> options.end_temperature
                 >> options.seed >> options.parameterization;
        auto result = BasinHoppingOptimizer(options).optimize(weights);
        write_matrix(result.best.binary);
        std::cout << result.best.log_ber << '\n';
        write_matrix(result.best.weights);
        write_matrix(result.current_history);
        write_matrix(result.best_history);
    } else if (mode == "curve") {
        BinaryMatrix matrix(rows, std::vector<int>(cols));
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                if (weights[i][j] != 0 && weights[i][j] != 1)
                    throw std::invalid_argument("Expected a binary matrix");
                matrix[i][j] = static_cast<int>(weights[i][j]);
            }
        }
        int count;
        std::cin >> count;
        for (int i = 0; i < count; ++i) {
            double channel;
            std::cin >> channel;
            std::cout << TrainableDensityEvolution(channel, iterations).binary_log_ber(matrix) << '\n';
        }
    } else {
        throw std::invalid_argument("Unknown optimization mode");
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
