#include "mlp_regressor.hpp"
#include "rmsprop.hpp"
#include "numerical_divergence.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <utility>
#include <cmath>
#include <stdexcept>

MLPRegressor::MLPRegressor(const MLPParams &params)
    : params_(params)
{
    if (params_.hidden_layers == 0 ||
        params_.hidden_width == 0)
    {
        throw std::invalid_argument(
            "Размеры скрытых слоёв должны быть положительными");
    }

    if (params_.epochs == 0)
    {
        throw std::invalid_argument(
            "Количество эпох должно быть положительным");
    }

    if (params_.activation != Activation::ReLU &&
        params_.activation != Activation::Sigmoid &&
        params_.activation != Activation::Tanh)
    {
        throw std::invalid_argument(
            "Недопустимая функция активации скрытых слоёв");
    }
}

double MLPRegressor::predict_one(
    std::span<const double> input) const
{
    std::vector<double> activations(input.begin(), input.end());

    for (const auto &layer : layers_)
    {
        activations = layer.forward(activations);
    }

    if (!std::isfinite(activations[0]))
    {
        throw NumericalDivergence(
            "Получено неконечное предсказание нейронной сети");
    }

    return activations[0];
}

void MLPRegressor::fit(
    const Matrix &features,
    std::span<const double> target)
{
    is_fitted_ = false;
    layers_.clear();
    loss_history_.clear();
    input_size_ = 0;

    if (features.rows() == 0 || features.cols() == 0)
    {
        throw std::invalid_argument(
            "Обучающая выборка не должна быть пустой");
    }

    if (features.rows() != target.size())
    {
        throw std::invalid_argument(
            "Количество объектов и целевых значений не совпадает");
    }

    for (double value : features.data())
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "Признаки должны содержать конечные значения");
        }
    }

    for (double value : target)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "Целевые значения должны быть конечными");
        }
    }

    input_size_ = features.cols();

    std::mt19937 rng(params_.random_state);
    std::vector<RMSprop> optimizers;

    layers_.reserve(params_.hidden_layers + 1); // +1 выходной
    optimizers.reserve(params_.hidden_layers + 1);

    std::size_t layer_input_size = input_size_;

    for (std::size_t i = 0; i < params_.hidden_layers; ++i)
    {
        layers_.emplace_back(
            layer_input_size,
            params_.hidden_width,
            params_.activation,
            rng);

        optimizers.emplace_back(
            layer_input_size,
            params_.hidden_width,
            params_);

        layer_input_size = params_.hidden_width;
    }

    layers_.emplace_back(
        layer_input_size,
        1,
        Activation::Linear,
        rng);

    optimizers.emplace_back(
        layer_input_size,
        1,
        params_);

    std::vector<std::size_t> indices(features.rows());
    std::iota(indices.begin(), indices.end(), 0);

    std::vector<double> input(input_size_);
    std::vector<double> loss_history;
    loss_history.reserve(params_.epochs);

    for (std::size_t epoch = 0; epoch < params_.epochs; ++epoch)
    {
        std::shuffle(indices.begin(), indices.end(), rng);

        for (std::size_t index : indices)
        {
            for (std::size_t j = 0; j < input_size_; ++j)
            {
                input[j] = features(index, j);
            }

            std::vector<std::vector<double>> activations;
            activations.reserve(layers_.size() + 1);
            activations.push_back(input);

            for (const auto &layer : layers_)
            {
                activations.push_back(
                    layer.forward(activations.back()));
            }

            double prediction = activations.back()[0];

            if (!std::isfinite(prediction))
            {
                throw NumericalDivergence(
                    "Получено неконечное предсказание при обучении");
            }

            std::vector<double> output_gradients{
                2.0 * (prediction - target[index])};

            if (!std::isfinite(output_gradients[0]))
            {
                throw NumericalDivergence(
                    "Получена неконечная производная функции потерь");
            }

            std::vector<LayerGradients> gradients;
            gradients.reserve(layers_.size());

            for (std::size_t i = layers_.size(); i > 0; --i)
            {
                gradients.push_back(
                    layers_[i - 1].backward(
                        activations[i - 1],
                        activations[i],
                        output_gradients));

                output_gradients =
                    std::move(gradients.back().input);
            }

            std::reverse(gradients.begin(), gradients.end());

            for (std::size_t i = 0; i < layers_.size(); ++i)
            {
                layers_[i].apply_gradients(
                    gradients[i],
                    optimizers[i]);
            }
        }

        double loss = 0.0;

        for (std::size_t i = 0; i < features.rows(); ++i)
        {
            for (std::size_t j = 0; j < input_size_; ++j)
            {
                input[j] = features(i, j);
            }

            double error = predict_one(input) - target[i];
            loss += error * error;
        }

        loss /= static_cast<double>(features.rows());

        if (!std::isfinite(loss))
        {
            throw NumericalDivergence(
                "Получено неконечное значение функции потерь");
        }

        loss_history.push_back(loss);
    }

    loss_history_ = std::move(loss_history);
    is_fitted_ = true;
}

std::vector<double> MLPRegressor::predict(
    const Matrix &features) const
{
    if (!is_fitted_)
    {
        throw std::logic_error(
            "Нейронная сеть ещё не обучена");
    }

    if (features.cols() != input_size_)
    {
        throw std::invalid_argument(
            "Количество признаков не соответствует размеру входа сети");
    }

    std::vector<double> result(features.rows());
    std::vector<double> input(input_size_);

    for (std::size_t i = 0; i < features.rows(); ++i)
    {
        for (std::size_t j = 0; j < input_size_; ++j)
        {
            input[j] = features(i, j);

            if (!std::isfinite(input[j]))
            {
                throw std::invalid_argument(
                    "Признаки должны содержать конечные значения");
            }
        }

        result[i] = predict_one(input);
    }

    return result;
}

const std::vector<double> &MLPRegressor::loss_history() const
{
    return loss_history_;
}