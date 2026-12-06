#pragma once

#include "enums.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

enum class Metric
{
    MSE,
    MAE,
    R2,
    Accuracy,
    Precision,
    Recall,
    F1
};

Metric parse_metric(const std::string &name);

std::string metric_to_string(Metric metric);

bool is_maximized(Metric metric);

void validate_metric(Metric metric, Task task);

std::vector<Metric> metrics_for_task(Task task);

double calculate_metric(
    Metric metric,
    std::span<const double> y_true,
    std::span<const double> y_pred,
    std::size_t num_classes = 0);