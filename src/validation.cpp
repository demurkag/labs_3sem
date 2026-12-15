#include "validation.hpp"
#include "evaluation.hpp"
#include "metrics.hpp"
#include "numerical_divergence.hpp"

#include <cmath>
#include <numeric>
#include <stdexcept>

CVResult cross_validate(
    const Dataset &train,
    const DatasetSchema &schema,
    const PreprocessingConfig &preprocessing_config,
    const ModelConfig &model_config,
    const std::vector<RowSplit> &folds)
{
    if (model_config.task != schema.task)
    {
        throw std::invalid_argument(
            "Тип задачи модели не совпадает со схемой");
    }

    validate_metric(model_config.scoring, model_config.task);

    if (folds.size() < 2)
    {
        throw std::invalid_argument(
            "Необходимо минимум два фолда");
    }

    for (const auto &fold : folds)
    {
        if (fold.train.empty() || fold.holdout.empty())
        {
            throw std::invalid_argument(
                "Обнаружена пустая часть фолда");
        }

        if (model_config.scoring == Metric::R2 &&
            fold.holdout.size() < 2)
        {
            throw std::invalid_argument(
                "Для R2 необходимо минимум два объекта "
                "в проверочной части фолда");
        }
    }

    CVResult result;
    result.config = model_config;

    result.fold_scores.reserve(folds.size());

    for (std::size_t i = 0; i < folds.size(); ++i)
    {
        const auto &fold = folds[i];

        Dataset fold_train = train.select_rows(fold.train);

        Dataset fold_validation = train.select_rows(fold.holdout);

        try
        {
            const auto trained = train_model(
                fold_train,
                schema,
                preprocessing_config,
                model_config);

            const auto y_validation =
                extract_target(fold_validation, schema);

            const auto predictions =
                predict_model(trained, fold_validation);

            const double score = calculate_metric(
                model_config.scoring,
                y_validation,
                predictions,
                schema.classes.size());

            if (!std::isfinite(score))
            {
                throw NumericalDivergence(
                    "Получено неконечное значение метрики");
            }

            result.fold_scores.push_back(score);
        }
        catch (const InvalidCandidate &e)
        {
            result.invalid_reason =
                "Fold " + std::to_string(i + 1) + ": " + e.what();

            return result;
        }
        catch (const NumericalDivergence &e)
        {
            result.invalid_reason =
                "Fold " + std::to_string(i + 1) +
                ": Численная расходимость: " + e.what();

            return result;
        }
    }

    const long double mean =
        std::accumulate(
            result.fold_scores.begin(),
            result.fold_scores.end(),
            0.0L) /
        result.fold_scores.size();

    long double variance = 0.0L;

    for (double score : result.fold_scores)
    {
        long double deviation = score - mean;

        variance += deviation * deviation;
    }

    variance /= result.fold_scores.size();

    result.mean = static_cast<double>(mean);

    result.stddev =
        static_cast<double>(std::sqrt(variance));

    return result;
}