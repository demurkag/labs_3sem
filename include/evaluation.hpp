#pragma once

#include "preprocessor.hpp"
#include "model_factory.hpp"
#include "metrics.hpp"

#include <memory>
#include <vector>
#include <filesystem>
#include <stdexcept>

class InvalidCandidate : public std::invalid_argument
{
public:
    using std::invalid_argument::invalid_argument;
};

struct TrainedModel
{
    Preprocessor preprocessor;
    std::unique_ptr<IModel> model;
};

struct MetricResult
{
    Metric metric;
    double train_score;
    double test_score;
};

struct EvaluationResult
{
    std::vector<MetricResult> metrics;

    std::vector<double> test_targets;
    std::vector<double> test_predictions;
};

TrainedModel train_model(
    const Dataset &train,
    const DatasetSchema &schema,
    const PreprocessingConfig &preprocessing_config,
    const ModelConfig &model_config);

std::vector<double> predict_model(
    const TrainedModel &trained,
    const Dataset &dataset);

EvaluationResult evaluate_model(
    const TrainedModel &trained,
    const Dataset &train,
    const Dataset &test,
    const DatasetSchema &schema);

void save_metrics(
    const EvaluationResult &result,
    const std::filesystem::path &filepath);

void save_predictions(
    const EvaluationResult &result,
    const std::filesystem::path &filepath);