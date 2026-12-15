#pragma once

#include "enums.hpp"
#include "metrics.hpp"
#include "random_forest_params.hpp"
#include "mlp_params.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

using ModelParams = std::variant<RandomForestParams, MLPParams>;

struct ModelConfig
{
    Task task = Task::Classification;
    Metric scoring = Metric::F1;

    ModelParams params = RandomForestParams{};
};

using SearchValue = std::variant<
    std::nullptr_t,
    bool,
    std::int64_t,
    std::uint64_t,
    double,
    std::string>;

struct SearchConfig
{
    ModelConfig model;

    std::size_t n_splits = 3;
    std::uint32_t random_state = 17;

    std::map<std::string, std::vector<SearchValue>> parameters;
};

ModelConfig load_model_config(
    const std::filesystem::path &filepath);

void save_model_config(
    const ModelConfig &config,
    const std::filesystem::path &filepath);

std::vector<SearchValue> make_integer_values(
    std::int64_t start,
    std::int64_t stop,
    std::int64_t step);

std::vector<SearchValue> make_real_values(
    double start,
    double stop,
    std::size_t count,
    bool logarithmic);

SearchConfig load_search_config(
    const std::filesystem::path &filepath);

std::vector<ModelConfig> generate_candidates(
    const SearchConfig &config);