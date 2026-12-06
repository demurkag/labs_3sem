#include "search.hpp"
#include "dataset_schema.hpp"

#include <optional>
#include <stdexcept>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>

std::vector<CVResult> run_grid_search(
    const Dataset &train,
    const DatasetSchema &schema,
    const PreprocessingConfig &preprocessing_config,
    const std::vector<ModelConfig> &candidates,
    const std::vector<RowSplit> &folds)
{
    if (candidates.empty())
    {
        throw std::invalid_argument(
            "Нет кандидатов для поиска");
    }

    std::vector<CVResult> results;

    results.reserve(candidates.size());

    for (const auto &candidate : candidates)
    {
        results.push_back(
            cross_validate(
                train,
                schema,
                preprocessing_config,
                candidate,
                folds));
    }

    return results;
}

std::size_t select_best_candidate(
    const std::vector<CVResult> &results)
{
    std::optional<std::size_t> best_index;

    for (std::size_t i = 0; i < results.size(); ++i)
    {
        const auto &current = results[i];

        if (!current.mean.has_value())
        {
            continue;
        }

        if (!best_index.has_value())
        {
            best_index = i;
            continue;
        }

        const auto &best = results[*best_index];

        bool better;

        if (is_maximized(current.config.scoring))
        {
            better = *current.mean > *best.mean;
        }
        else
        {
            better = *current.mean < *best.mean;
        }

        if (better)
        {
            best_index = i;
        }
    }

    if (!best_index.has_value())
    {
        throw std::runtime_error(
            "Нет допустимых кандидатов");
    }

    return *best_index;
}

namespace
{
    std::string max_features_to_string(
        const FeatureSearchParams &params)
    {
        switch (params.mode)
        {
        case FeatureMode::All:
            return "all";

        case FeatureMode::Sqrt:
            return "sqrt";

        case FeatureMode::Count:
            return std::to_string(params.count);
        }

        throw std::invalid_argument(
            "Неизвестный режим max_features");
    }

    std::string csv_escape(const std::string &value)
    {
        std::string result = "\"";

        for (char c : value)
        {
            if (c == '"')
            {
                result += '"';
            }

            result += c;
        }

        result += '"';

        return result;
    }
}

void save_search_results(
    const std::vector<CVResult> &results,
    std::size_t n_splits,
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

    file << "candidate_id,task,scoring,"
         << "n_estimators,bootstrap,max_samples,"
         << "max_features,max_depth,"
         << "min_samples_split,min_samples_leaf,"
         << "random_state,n_jobs";

    for (std::size_t i = 0; i < n_splits; ++i)
    {
        file << ",fold_" << i + 1;
    }

    file << ",mean,stddev,valid,invalid_reason\n";

    for (std::size_t i = 0; i < results.size(); ++i)
    {
        const auto &result = results[i];
        const auto &params = result.config.params;

        file << i << ','
             << task_to_string(result.config.task) << ','
             << metric_to_string(result.config.scoring) << ','
             << params.n_estimators << ','
             << std::boolalpha << params.bootstrap << ',';

        if (params.max_samples.has_value())
            file << *params.max_samples;
        else
            file << "null";

        file << ','
             << max_features_to_string(params.max_features)
             << ',';

        if (params.max_depth.has_value())
            file << *params.max_depth;
        else
            file << "null";

        file << ','
             << params.min_samples_split << ','
             << params.min_samples_leaf << ','
             << params.random_state << ','
             << params.n_jobs;

        for (std::size_t f = 0; f < n_splits; ++f)
        {
            file << ',';

            if (f < result.fold_scores.size())
            {
                file << result.fold_scores[f];
            }
        }

        file << ',';

        if (result.mean.has_value())
        {
            file << *result.mean;
        }

        file << ',';

        if (result.stddev.has_value())
        {
            file << *result.stddev;
        }

        file << ','
             << result.mean.has_value()
             << ','
             << csv_escape(result.invalid_reason)
             << '\n';
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Ошибка сохранения результатов поиска");
    }
}