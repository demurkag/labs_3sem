#pragma once

#include <stdexcept>
#include <string>

/**
 * @brief Исключение, возникающее при обнаружении
 * численной расходимости модели.
 */
class NumericalDivergence : public std::runtime_error
{
public:
    explicit NumericalDivergence(const std::string &message)
        : std::runtime_error(message)
    {
    }
};