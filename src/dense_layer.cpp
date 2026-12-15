#include "dense_layer.hpp"
#include "rmsprop.hpp"
#include "numerical_divergence.hpp"

#include <cmath>
#include <stdexcept>

DenseLayer::DenseLayer(
    std::size_t input_size,
    std::size_t output_size,
    Activation activation,
    std::mt19937 &rng)
    : weights_(output_size, input_size, Layout::RowMajor),
      biases_(output_size, 0.0),
      activation_(activation)
{
    if (input_size == 0 || output_size == 0)
    {
        throw std::invalid_argument(
            "Размеры полносвязного слоя должны быть положительными");
    }

    double limit;

    if (activation_ == Activation::ReLU)
    {
        limit = std::sqrt(6.0 / input_size);
    }
    else
    {
        limit = std::sqrt(
            6.0 / (static_cast<double>(input_size) + output_size));
    }

    std::uniform_real_distribution<double> distribution(-limit, limit);

    for (double &weight : weights_.data())
    {
        weight = distribution(rng);
    }
}

std::vector<double> DenseLayer::forward(
    std::span<const double> input) const
{
    if (input.size() != weights_.cols())
    {
        throw std::invalid_argument(
            "Количество входных значений не соответствует размеру слоя");
    }

    std::vector<double> result(weights_.rows());

    for (std::size_t i = 0; i < weights_.rows(); ++i)
    {
        double sum = biases_[i];

        for (std::size_t j = 0; j < weights_.cols(); ++j)
        {
            sum += weights_(i, j) * input[j];
        }

        if (!std::isfinite(sum))
        {
            throw NumericalDivergence(
                "Получена неконечная взвешенная сумма");
        }

        result[i] = activate(sum, activation_);

        if (!std::isfinite(result[i]))
        {
            throw NumericalDivergence(
                "Получено неконечное значение активации");
        }
    }

    return result;
}

LayerGradients DenseLayer::backward(
    std::span<const double> input,
    std::span<const double> output,
    std::span<const double> output_gradients) const
{
    if (input.size() != weights_.cols())
    {
        throw std::invalid_argument(
            "Количество входных значений не соответствует размеру слоя");
    }

    if (output.size() != weights_.rows() ||
        output_gradients.size() != weights_.rows())
    {
        throw std::invalid_argument(
            "Размер выходных значений или градиентов не соответствует размеру слоя");
    }

    LayerGradients result{
        Matrix(weights_.rows(), weights_.cols(), Layout::RowMajor),
        std::vector<double>(weights_.rows(), 0.0),
        std::vector<double>(weights_.cols(), 0.0)};

    for (std::size_t i = 0; i < weights_.rows(); ++i)
    {
        double delta = output_gradients[i] *
                       activation_derivative_from_output(
                           output[i], activation_);

        if (!std::isfinite(delta))
        {
            throw NumericalDivergence(
                "Получено неконечное значение delta");
        }

        result.biases[i] = delta;

        for (std::size_t j = 0; j < weights_.cols(); ++j)
        {
            result.weights(i, j) = delta * input[j];

            result.input[j] += weights_(i, j) * delta;

            if (!std::isfinite(result.weights(i, j)) ||
                !std::isfinite(result.input[j]))
            {
                throw NumericalDivergence(
                    "Получено неконечное значение градиента");
            }
        }
    }

    return result;
}

void DenseLayer::apply_gradients(
    const LayerGradients &gradients,
    RMSprop &optimizer)
{
    optimizer.step(
        weights_,
        biases_,
        gradients.weights,
        gradients.biases);
}