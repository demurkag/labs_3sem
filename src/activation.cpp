#include "activation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

double activate(double x, Activation activation)
{
    switch (activation)
    {
    case Activation::ReLU:
        return std::max(0.0, x);

    case Activation::Sigmoid:
    {
        if (x >= 0.0)
            return 1.0 / (1.0 + std::exp(-x));

        double e = std::exp(x);
        return e / (1.0 + e);
    }

    case Activation::Tanh:
        return std::tanh(x);

    case Activation::Linear:
        return x;
    }
    throw std::invalid_argument("Неизвестная функция активации");
}

double activation_derivative_from_output(
    double a, Activation activation)
{
    switch (activation)
    {
    case Activation::ReLU:
        return a > 0.0 ? 1.0 : 0.0;

    case Activation::Sigmoid:
        return a * (1.0 - a);

    case Activation::Tanh:
        return 1.0 - a * a;

    case Activation::Linear:
        return 1.0;
    }
    throw std::invalid_argument("Неизвестная функция активации");
}

std::string activation_to_string(Activation activation)
{
    switch (activation)
    {
    case Activation::ReLU:
        return "relu";

    case Activation::Sigmoid:
        return "sigmoid";

    case Activation::Tanh:
        return "tanh";

    case Activation::Linear:
        return "linear";
    }

    throw std::invalid_argument(
        "Неизвестная функция активации");
}