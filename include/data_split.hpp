#pragma once

#include "enums.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

struct RowSplit
{
    std::vector<std::size_t> train;
    std::vector<std::size_t> holdout;
};

RowSplit train_test_split(
    std::span<const double> y,
    Task task,
    double test_size,
    std::uint32_t random_state);

std::vector<RowSplit> make_folds(
    std::span<const double> y,
    Task task,
    std::size_t n_splits,
    std::uint32_t random_state);