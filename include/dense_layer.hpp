#pragma once

#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "matrix.hpp"
#include "activation.hpp"

/**
 * @brief Градиенты полносвязного слоя.
 */
struct LayerGradients
{
    Matrix weights;
    std::vector<double> biases;
    std::vector<double> input;
};

class RMSprop;

/**
 * @brief Полносвязный слой нейронной сети.
 */
class DenseLayer
{
private:
    Matrix weights_;
    std::vector<double> biases_;
    Activation activation_;

public:
    /**
     * @brief Создаёт слой и инициализирует его параметры.
     * @param input_size Количество входных значений.
     * @param output_size Количество нейронов слоя.
     * @param activation Функция активации.
     * @param rng Генератор случайных чисел.
     */
    DenseLayer(
        std::size_t input_size,
        std::size_t output_size,
        Activation activation,
        std::mt19937 &rng);

    /**
     * @brief Выполняет прямое распространение через слой.
     * @param input Входные значения.
     * @return Значения активаций нейронов слоя.
     */
    std::vector<double> forward(
        std::span<const double> input) const;

    /**
     * @brief Выполняет обратное распространение через слой.
     * @param input Входные значения слоя.
     * @param output Значения активаций нейронов слоя.
     * @param output_gradients Градиенты функции потерь
     *        по выходным значениям слоя.
     * @return Градиенты по весам, смещениям и входным значениям.
     */
    LayerGradients backward(
        std::span<const double> input,
        std::span<const double> output,
        std::span<const double> output_gradients) const;

    /**
     * @brief Обновляет параметры слоя с помощью RMSprop.
     * @param gradients Градиенты параметров слоя.
     * @param optimizer Оптимизатор слоя.
     */
    void apply_gradients(
        const LayerGradients &gradients,
        RMSprop &optimizer);
};
