#pragma once

#include "validation.hpp"

#include <filesystem>

std::vector<CVResult> run_grid_search(
    const Dataset &train,
    const DatasetSchema &schema,
    const PreprocessingConfig &preprocessing_config,
    const std::vector<ModelConfig> &candidates,
    const std::vector<RowSplit> &folds);

std::size_t select_best_candidate(
    const std::vector<CVResult> &results);

void save_search_results(
    const std::vector<CVResult> &results,
    std::size_t n_splits,
    const std::filesystem::path &filepath);