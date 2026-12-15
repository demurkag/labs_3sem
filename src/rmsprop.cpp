#include "rmsprop.hpp"
#include "numerical_divergence.hpp"

#include <cmath>
#include <stdexcept>

RMSprop::RMSprop(
    std::size_t input_size,
    std::size_t output_size,
    const MLPParams &params)
    : weight_avg_squares_(
          output_size, input_size, Layout::RowMajor),
      bias_avg_squares_(output_size, 0.0),
      learning_rate_(params.learning_rate),
      rho_(params.rho),
      epsilon_(params.epsilon)
{
    if (input_size == 0 || output_size == 0)
    {
        throw std::invalid_argument(
            "Размеры слоя должны быть положительными");
    }

    if (!std::isfinite(learning_rate_) ||
        learning_rate_ <= 0.0)
    {
        throw std::invalid_argument(
            "Скорость обучения должна быть положительной");
    }

    if (!std::isfinite(rho_) ||
        rho_ < 0.0 || rho_ >= 1.0)
    {
        throw std::invalid_argument(
            "Коэффициент затухания должен принадлежать [0, 1)");
    }

    if (!std::isfinite(epsilon_) || epsilon_ <= 0.0)
    {
        throw std::invalid_argument(
            "Эпсилон должен быть положительным");
    }
}

void RMSprop::update_parameter(
    double &parameter,
    double gradient,
    double &avg_square) const
{
    if (!std::isfinite(gradient))
    {
        throw NumericalDivergence(
            "RMSprop получил неконечный градиент");
    }

    const double new_avg_square =
        rho_ * avg_square +
        (1.0 - rho_) * gradient * gradient;

    if (!std::isfinite(new_avg_square))
    {
        throw NumericalDivergence(
            "Переполнение накопителя RMSprop");
    }

    const double new_parameter =
        parameter - learning_rate_ * gradient /
                        (std::sqrt(new_avg_square) + epsilon_);

    if (!std::isfinite(new_parameter))
    {
        throw NumericalDivergence(
            "Получено неконечное значение параметра");
    }

    avg_square = new_avg_square;
    parameter = new_parameter;
}

void RMSprop::step(
    Matrix &weights,
    std::span<double> biases,
    const Matrix &weight_gradients,
    std::span<const double> bias_gradients)
{
    if (weights.rows() != weight_avg_squares_.rows() ||
        weights.cols() != weight_avg_squares_.cols() ||
        weights.rows() != weight_gradients.rows() ||
        weights.cols() != weight_gradients.cols() ||
        biases.size() != bias_avg_squares_.size() ||
        biases.size() != bias_gradients.size())
    {
        throw std::invalid_argument(
            "Размеры параметров и градиентов не соответствуют оптимизатору");
    }

    for (std::size_t i = 0; i < weights.rows(); ++i)
    {
        for (std::size_t j = 0; j < weights.cols(); ++j)
        {
            update_parameter(
                weights(i, j),
                weight_gradients(i, j),
                weight_avg_squares_(i, j));
        }

        update_parameter(
            biases[i],
            bias_gradients[i],
            bias_avg_squares_[i]);
    }
}