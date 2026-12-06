#include "feature_importance.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>

namespace
{
    Dataset permute_feature(
        const Dataset &dataset,
        const std::string &feature_name,
        std::mt19937 &generator)
    {
        const auto &columns = dataset.get_columns();

        if (!columns.contains(feature_name))
        {
            throw std::invalid_argument(
                "Неизвестный признак: " + feature_name);
        }

        Dataset result;

        for (const auto &name : dataset.get_feature_names())
        {
            Column column = columns.at(name);

            if (name == feature_name)
            {
                if (std::holds_alternative<NumericColumn>(column))
                {
                    auto &values = std::get<NumericColumn>(column).values;

                    std::shuffle(
                        values.begin(),
                        values.end(),
                        generator);
                }
                else
                {
                    auto &values = std::get<CategoricalColumn>(column).values;

                    std::shuffle(
                        values.begin(),
                        values.end(),
                        generator);
                }
            }

            result.add_column(name, column);
        }

        return result;
    }
}

std::vector<FeatureImportance> permutation_importance(
    const TrainedModel &trained,
    const Dataset &test,
    const DatasetSchema &schema,
    Metric scoring,
    std::size_t n_repeats,
    std::uint32_t random_state)
{
    if (n_repeats == 0)
    {
        throw std::invalid_argument(
            "Количество повторений должно быть положительным");
    }

    validate_metric(scoring, schema.task);

    const auto y_test = extract_target(test, schema);

    const auto baseline_predictions =
        predict_model(trained, test);

    const double baseline = calculate_metric(
        scoring,
        y_test,
        baseline_predictions,
        schema.classes.size());

    std::mt19937 generator(random_state);

    std::vector<FeatureImportance> results;

    results.reserve(schema.feature_names.size());

    for (const auto &feature_name : schema.feature_names)
    {
        std::vector<double> importances;

        importances.reserve(n_repeats);

        for (std::size_t r = 0; r < n_repeats; ++r)
        {
            Dataset permuted_test = permute_feature(
                test,
                feature_name,
                generator);

            const auto predictions =
                predict_model(trained, permuted_test);

            const double score = calculate_metric(
                scoring,
                y_test,
                predictions,
                schema.classes.size());

            double importance;

            if (is_maximized(scoring))
            {
                importance = baseline - score;
            }
            else
            {
                importance = score - baseline;
            }

            importances.push_back(importance);
        }

        const long double mean =
            std::accumulate(
                importances.begin(),
                importances.end(),
                0.0L) /
            importances.size();

        long double variance = 0.0L;

        for (double importance : importances)
        {
            const long double deviation =
                importance - mean;

            variance += deviation * deviation;
        }

        variance /= importances.size();

        results.push_back({feature_name,
                           static_cast<double>(mean),
                           static_cast<double>(std::sqrt(variance))});
    }

    std::stable_sort(
        results.begin(),
        results.end(),
        [](const FeatureImportance &a,
           const FeatureImportance &b)
        {
            return a.mean > b.mean;
        });

    return results;
}

void save_feature_importance(
    const std::vector<FeatureImportance> &results,
    const std::filesystem::path &filepath)
{
    std::ofstream file(filepath);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Не удалось открыть файл: " + filepath.string());
    }

    file.imbue(std::locale::classic());

    file << std::setprecision(
        std::numeric_limits<double>::max_digits10);

    file << "feature,mean_importance,stddev\n";

    for (const auto &result : results)
    {
        file << '"';

        for (char c : result.feature_name)
        {
            if (c == '"')
            {
                file << '"';
            }

            file << c;
        }

        file << "\","
             << result.mean << ','
             << result.stddev << '\n';
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Ошибка сохранения важности признаков");
    }
}