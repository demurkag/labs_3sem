#pragma once

#include "evaluation.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <filesystem>

struct FeatureImportance
{
    std::string feature_name;

    double mean;
    double stddev;
};

std::vector<FeatureImportance> permutation_importance(
    const TrainedModel &trained,
    const Dataset &test,
    const DatasetSchema &schema,
    Metric scoring,
    std::size_t n_repeats,
    std::uint32_t random_state);

void save_feature_importance(
    const std::vector<FeatureImportance> &results,
    const std::filesystem::path &filepath);