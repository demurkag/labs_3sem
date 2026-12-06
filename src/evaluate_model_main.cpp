#include "dataset_schema.hpp"
#include "model_config.hpp"
#include "evaluation.hpp"
#include "feature_importance.hpp"
#include "cxxopts.hpp"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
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

    template <typename T>
    T parse_unsigned(
        const std::string &text,
        const std::string &name)
    {
        T value = 0;

        const auto result = std::from_chars(
            text.data(),
            text.data() + text.size(),
            value);

        if (result.ec != std::errc{} ||
            result.ptr != text.data() + text.size())
        {
            throw std::invalid_argument(
                "Некорректное значение --" + name);
        }

        return value;
    }
}

int main(int argc, char **argv)
{
    try
    {
        cxxopts::Options options(
            "evaluate_model",
            "Итоговая оценка случайного леса");

        options.add_options()("train",
                              "Обучающая выборка",
                              cxxopts::value<std::string>())

            ("test",
             "Тестовая выборка",
             cxxopts::value<std::string>())

                ("schema",
                 "Схема датасета",
                 cxxopts::value<std::string>())

                    ("preprocessing-config",
                     "Конфигурация предобработки",
                     cxxopts::value<std::string>())

                        ("model-config",
                         "Конкретная конфигурация модели",
                         cxxopts::value<std::string>())

                            ("metrics-output",
                             "Файл метрик",
                             cxxopts::value<std::string>())

                                ("predictions-output",
                                 "Файл предсказаний",
                                 cxxopts::value<std::string>())

                                    ("feature-importance",
                                     "Вычислить важность признаков",
                                     cxxopts::value<bool>()
                                         ->default_value("false")
                                         ->implicit_value("true"))

                                        ("importance-repeats",
                                         "Количество повторений",
                                         cxxopts::value<std::string>()
                                             ->default_value("5"))

                                            ("importance-random-state",
                                             "Seed перестановок",
                                             cxxopts::value<std::string>()
                                                 ->default_value("123"))

                                                ("importance-output",
                                                 "Файл важности признаков",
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
                 "test",
                 "schema",
                 "preprocessing-config",
                 "model-config",
                 "metrics-output",
                 "predictions-output"})
        {
            if (!args.count(name))
            {
                throw std::invalid_argument(
                    "Не указан аргумент --" + std::string(name));
            }
        }

        const std::filesystem::path train_path =
            args["train"].as<std::string>();

        const std::filesystem::path test_path =
            args["test"].as<std::string>();

        const std::filesystem::path schema_path =
            args["schema"].as<std::string>();

        const std::filesystem::path preprocessing_path =
            args["preprocessing-config"].as<std::string>();

        const std::filesystem::path model_path =
            args["model-config"].as<std::string>();

        const std::filesystem::path metrics_path =
            args["metrics-output"].as<std::string>();

        const std::filesystem::path predictions_path =
            args["predictions-output"].as<std::string>();

        const bool use_importance =
            args["feature-importance"].as<bool>();

        std::size_t n_repeats = 0;
        std::uint32_t importance_seed = 0;

        std::filesystem::path importance_path;

        std::vector<std::filesystem::path> paths = {
            train_path,
            test_path,
            schema_path,
            preprocessing_path,
            model_path,
            metrics_path,
            predictions_path};

        if (use_importance)
        {
            if (!args.count("importance-output"))
            {
                throw std::invalid_argument(
                    "Не указан --importance-output");
            }

            importance_path =
                args["importance-output"].as<std::string>();

            n_repeats = parse_unsigned<std::size_t>(
                args["importance-repeats"].as<std::string>(),
                "importance-repeats");

            importance_seed = parse_unsigned<std::uint32_t>(
                args["importance-random-state"].as<std::string>(),
                "importance-random-state");

            if (n_repeats == 0)
            {
                throw std::invalid_argument(
                    "Количество повторений должно быть больше 0");
            }

            paths.push_back(importance_path);
        }

        validate_paths(paths);

        const auto schema = load_schema(schema_path);

        const auto train = load_prepared_dataset(
            train_path,
            schema);

        const auto test = load_prepared_dataset(
            test_path,
            schema);

        const auto preprocessing_config =
            load_preprocessing_config(preprocessing_path);

        const auto model_config =
            load_model_config(model_path);

        create_parent_directory(metrics_path);
        create_parent_directory(predictions_path);

        if (use_importance)
        {
            create_parent_directory(importance_path);
        }

        std::cout << "Task: "
                  << task_to_string(schema.task) << '\n';

        std::cout << "Scoring: "
                  << metric_to_string(model_config.scoring)
                  << '\n';

        std::cout << "Train rows: "
                  << train.get_num_rows() << '\n';

        std::cout << "Test rows: "
                  << test.get_num_rows() << '\n';

        std::cout << "\nTraining model..." << std::endl;

        const auto trained = train_model(
            train,
            schema,
            preprocessing_config,
            model_config);

        const auto evaluation = evaluate_model(
            trained,
            train,
            test,
            schema);

        save_metrics(evaluation, metrics_path);

        save_predictions(evaluation, predictions_path);

        std::cout << '\n'
                  << std::left
                  << std::setw(15) << "Metric"
                  << std::setw(15) << "Train"
                  << std::setw(15) << "Test"
                  << '\n';

        std::cout << std::fixed
                  << std::setprecision(6);

        for (const auto &row : evaluation.metrics)
        {
            std::cout
                << std::setw(15)
                << metric_to_string(row.metric)
                << std::setw(15)
                << row.train_score
                << std::setw(15)
                << row.test_score
                << '\n';
        }

        if (use_importance)
        {
            std::cout
                << "\nCalculating feature importance..."
                << std::endl;

            std::cout << "Repeats: "
                      << n_repeats << '\n';

            std::cout << "Importance seed: "
                      << importance_seed << '\n';

            const auto importance =
                permutation_importance(
                    trained,
                    test,
                    schema,
                    model_config.scoring,
                    n_repeats,
                    importance_seed);

            save_feature_importance(
                importance,
                importance_path);

            std::cout << '\n'
                      << std::setw(18) << "Feature"
                      << std::setw(18) << "Mean importance"
                      << std::setw(15) << "Stddev"
                      << '\n';

            for (const auto &row : importance)
            {
                std::cout
                    << std::setw(18) << row.feature_name
                    << std::setw(18) << row.mean
                    << std::setw(15) << row.stddev
                    << '\n';
            }

            std::cout << "\nImportance saved to: "
                      << importance_path << '\n';
        }

        std::cout << "\nMetrics saved to: "
                  << metrics_path << '\n';

        std::cout << "Predictions saved to: "
                  << predictions_path << '\n';

        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
