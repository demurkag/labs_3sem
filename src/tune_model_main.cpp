#include "dataset_schema.hpp"
#include "data_split.hpp"
#include "preprocessor.hpp"
#include "model_config.hpp"
#include "search.hpp"
#include "cxxopts.hpp"

#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace
{
    void create_parent_directory(
        const std::filesystem::path &filepath)
    {
        const auto parent = filepath.parent_path();

        if (!parent.empty())
        {
            std::filesystem::create_directories(parent);
        }
    }

    void validate_paths(
        const std::vector<std::filesystem::path> &paths)
    {
        std::unordered_set<std::string> unique_paths;

        for (const auto &path : paths)
        {
            if (path.empty())
            {
                throw std::invalid_argument(
                    "Пустой путь к файлу");
            }

            auto normalized =
                std::filesystem::weakly_canonical(
                    std::filesystem::absolute(path));

            if (!unique_paths.insert(
                                 normalized.string())
                     .second)
            {
                throw std::invalid_argument(
                    "Пути к файлам должны различаться");
            }
        }
    }
}

int main(int argc, char **argv)
{
    try
    {
        cxxopts::Options options(
            "tune_model",
            "Подбор гиперпараметров случайного леса");

        options.add_options()("train",
                              "Обучающая выборка",
                              cxxopts::value<std::string>())

            ("schema",
             "Схема датасета",
             cxxopts::value<std::string>())

                ("preprocessing-config",
                 "Конфигурация предобработки",
                 cxxopts::value<std::string>())

                    ("config",
                     "Конфигурация поиска",
                     cxxopts::value<std::string>())

                        ("results-output",
                         "Файл результатов поиска",
                         cxxopts::value<std::string>())

                            ("best-config-output",
                             "Файл лучшей конфигурации",
                             cxxopts::value<std::string>())

                                ("h,help", "Справка");

        const auto args = options.parse(argc, argv);

        if (args.count("help"))
        {
            std::cout << options.help() << '\n';
            return 0;
        }

        for (const auto &name : {
                 "train",
                 "schema",
                 "preprocessing-config",
                 "config",
                 "results-output",
                 "best-config-output"})
        {
            if (!args.count(name))
            {
                throw std::invalid_argument(
                    "Не указан аргумент --" + std::string(name));
            }
        }

        const std::filesystem::path train_path =
            args["train"].as<std::string>();

        const std::filesystem::path schema_path =
            args["schema"].as<std::string>();

        const std::filesystem::path preprocessing_path =
            args["preprocessing-config"].as<std::string>();

        const std::filesystem::path config_path =
            args["config"].as<std::string>();

        const std::filesystem::path results_path =
            args["results-output"].as<std::string>();

        const std::filesystem::path best_path =
            args["best-config-output"].as<std::string>();

        const auto saved_search_path =
            best_path.parent_path() /
            (best_path.stem().string() + "_search.json");

        const auto saved_preprocessing_path =
            best_path.parent_path() /
            (best_path.stem().string() + "_preprocessing.json");

        validate_paths({train_path,
                        schema_path,
                        preprocessing_path,
                        config_path,
                        results_path,
                        best_path,
                        saved_search_path,
                        saved_preprocessing_path});

        const auto schema = load_schema(schema_path);

        const auto train = load_prepared_dataset(
            train_path,
            schema);

        const auto preprocessing_config =
            load_preprocessing_config(preprocessing_path);

        const auto search_config =
            load_search_config(config_path);

        if (search_config.model.task != schema.task)
        {
            throw std::invalid_argument(
                "Тип задачи в конфиге не совпадает со схемой");
        }

        const auto candidates =
            generate_candidates(search_config);

        const auto y = extract_target(train, schema);

        const auto folds = make_folds(
            y,
            schema.task,
            search_config.n_splits,
            search_config.random_state);

        if (candidates.size() >
            std::numeric_limits<std::size_t>::max() / folds.size())
        {
            throw std::length_error(
                "Слишком большое количество обучений");
        }

        std::cout << "Task: "
                  << task_to_string(schema.task) << '\n';

        std::cout << "Scoring: "
                  << metric_to_string(
                         search_config.model.scoring)
                  << '\n';

        std::cout << "Train rows: "
                  << train.get_num_rows() << '\n';

        std::cout << "Candidates: "
                  << candidates.size() << '\n';

        std::cout << "Folds: "
                  << folds.size() << '\n';

        std::cout << "Planned fits: "
                  << candidates.size() * folds.size()
                  << std::endl;

        create_parent_directory(results_path);
        create_parent_directory(best_path);

        const auto results = run_grid_search(
            train,
            schema,
            preprocessing_config,
            candidates,
            folds);

        save_search_results(
            results,
            folds.size(),
            results_path);

        std::filesystem::copy_file(
            config_path,
            saved_search_path,
            std::filesystem::copy_options::overwrite_existing);

        std::filesystem::copy_file(
            preprocessing_path,
            saved_preprocessing_path,
            std::filesystem::copy_options::overwrite_existing);

        const std::size_t best_index =
            select_best_candidate(results);

        const auto &best = results.at(best_index);

        save_model_config(best.config, best_path);

        std::cout << "\nBest candidate: "
                  << best_index << '\n';

        std::cout << "Best mean score: "
                  << *best.mean << '\n';

        std::cout << "Standard deviation: "
                  << *best.stddev << '\n';

        std::cout << "Search results: "
                  << results_path << '\n';

        std::cout << "Best config: "
                  << best_path << '\n';

        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}