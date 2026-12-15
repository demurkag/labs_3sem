#pragma once

#include <string>

/**
 * @brief Тип функции активации.
 */
enum class Activation
{
    ReLU,
    Sigmoid,
    Tanh,
    Linear
};

/**
 * @brief Вычисляет значение функции активации.
 * @param x Входное значение.
 * @param activation Тип функции активации.
 * @return Значение функции активации.
 */
double activate(double x, Activation activation);

/**
 * @brief Вычисляет производную функции активации
 *        по результату её применения.
 * @param a Значение функции активации.
 * @param activation Тип функции активации.
 * @return Значение производной функции активации.
 */
double activation_derivative_from_output(
    double a, Activation activation);

/**
 * @brief Преобразует тип функции активации в строку.
 */
std::string activation_to_string(Activation activation);