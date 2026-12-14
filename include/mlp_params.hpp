#pragma once

#include <cstddef>
#include <cstdint>

#include "activation.hpp"

/**
 * @brief Гиперпараметры многослойного перцептрона.
 */
struct MLPParams
{
    std::size_t hidden_layers = 2;
    std::size_t hidden_width = 32;

    Activation activation = Activation::Tanh;

    std::size_t epochs = 300;
    double learning_rate = 0.001;

    double rho = 0.9;
    double epsilon = 1e-8;

    std::uint32_t random_state = 42;
};