#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "matrix.hpp"
#include "mlp_params.hpp"

/**
 * @brief Оптимизатор RMSprop для полносвязного слоя.
 */
class RMSprop
{
private:
    Matrix weight_avg_squares_;
    std::vector<double> bias_avg_squares_;

    double learning_rate_;
    double rho_;
    double epsilon_;

    void update_parameter(
        double &parameter,
        double gradient,
        double &avg_square) const;

public:
    RMSprop(
        std::size_t input_size,
        std::size_t output_size,
        const MLPParams &params);

    /**
     * @brief Обновляет веса и смещения слоя
     * на основе вычисленных градиентов.
     */
    void step(
        Matrix &weights,
        std::span<double> biases,
        const Matrix &weight_gradients,
        std::span<const double> bias_gradients);
};