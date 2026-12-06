#pragma once

#include "data_split.hpp"
#include "preprocessor.hpp"
#include "model_config.hpp"

#include <optional>
#include <string>
#include <vector>

struct CVResult
{
    ModelConfig config;

    std::vector<double> fold_scores;

    std::optional<double> mean;
    std::optional<double> stddev; // отклонение

    std::string invalid_reason;
};

CVResult cross_validate(
    const Dataset &train,
    const DatasetSchema &schema,
    const PreprocessingConfig &preprocessing_config,
    const ModelConfig &model_config,
    const std::vector<RowSplit> &folds);