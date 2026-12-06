#include "dataset.hpp"
#include "dataset_schema.hpp"
#include "data_split.hpp"
#include "cxxopts.hpp"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <vector>

namespace
{
    void create_parent_directory(const std::filesystem::path &filepath)
    {
        const auto parent = filepath.parent_path();

        if (!parent.empty())
        {
            std::filesystem::create_directories(parent);
        }
    }

    std::uint32_t parse_random_state(const std::string &value)
    {
        std::uint32_t seed = 0;

        auto [ptr, ec] = std::from_chars(
            value.data(),
            value.data() + value.size(),
            seed);

        if (ec != std::errc{} ||
            ptr != value.data() + value.size())
        {
            throw std::invalid_argument(
                "Некорректный random-state: " + value);
        }

        return seed;
    }
}

int main(int argc, char *argv[])
{
    try
    {
        cxxopts::Options options(
            "prepare_data",
            "Подготовка train/test и статистик датасета");

        options.add_options()("input", "Путь к исходному CSV",
                              cxxopts::value<std::string>())

            ("target", "Имя целевого столбца",
             cxxopts::value<std::string>())

                ("task", "Тип задачи: classification или regression",
                 cxxopts::value<std::string>())

                    ("exclude", "Исключаемые столбцы через запятую",
                     cxxopts::value<std::string>())

                        ("train-output", "Путь сохранения train",
                         cxxopts::value<std::string>())

                            ("test-output", "Путь сохранения test",
                             cxxopts::value<std::string>())

                                ("schema-output", "Путь сохранения схемы",
                                 cxxopts::value<std::string>())

                                    ("stats-output", "Путь сохранения статистик",
                                     cxxopts::value<std::string>())

                                        ("test-size", "Доля тестовой выборки",
                                         cxxopts::value<double>()->default_value("0.2"))

                                            ("random-state", "Seed разбиения",
                                             cxxopts::value<std::string>()->default_value("42"))

                                                ("help", "Вывести справку");

        auto result = options.parse(argc, argv);

        if (result.count("help"))
        {
            std::cout << options.help() << '\n';
            return 0;
        }

        for (const std::string name : {
                 "input", "target", "task",
                 "train-output", "test-output",
                 "schema-output", "stats-output"})
        {
            if (!result.count(name))
            {
                throw std::invalid_argument(
                    "Не указан обязательный аргумент --" + name);
            }
        }

        const std::filesystem::path input_path =
            result["input"].as<std::string>();

        const std::filesystem::path train_path =
            result["train-output"].as<std::string>();

        const std::filesystem::path test_path =
            result["test-output"].as<std::string>();

        const std::filesystem::path schema_path =
            result["schema-output"].as<std::string>();

        const std::filesystem::path stats_path =
            result["stats-output"].as<std::string>();

        const std::string target =
            result["target"].as<std::string>();

        const Task task =
            parse_task(result["task"].as<std::string>());

        const double test_size =
            result["test-size"].as<double>();

        const std::uint32_t random_state =
            parse_random_state(
                result["random-state"].as<std::string>());

        std::unordered_set<std::string> excluded_columns;

        if (result.count("exclude"))
        {
            auto names = split(
                result["exclude"].as<std::string>(), ',');

            for (const auto &name : names)
            {
                if (name.empty())
                {
                    throw std::invalid_argument(
                        "Пустое имя исключаемого столбца");
                }

                excluded_columns.insert(name);
            }
        }

        const std::vector<std::filesystem::path> paths = {
            input_path,
            train_path,
            test_path,
            schema_path,
            stats_path};

        std::unordered_set<std::string> unique_paths;

        for (const auto &path : paths)
        {
            if (path.empty())
            {
                throw std::invalid_argument("Пустой путь файла");
            }

            auto normalized = std::filesystem::weakly_canonical(
                std::filesystem::absolute(path));

            if (!unique_paths.insert(normalized.string()).second)
            {
                throw std::invalid_argument(
                    "Пути входного и выходных файлов "
                    "должны различаться");
            }
        }

        Dataset dataset = load_dataset(input_path);

        DatasetSchema schema = make_schema(
            dataset,
            task,
            target,
            excluded_columns);

        const auto y = extract_target(dataset, schema);

        const RowSplit row_split = train_test_split(
            y,
            task,
            test_size,
            random_state);

        Dataset train =
            dataset.select_rows(row_split.train);

        Dataset test =
            dataset.select_rows(row_split.holdout);

        create_parent_directory(train_path);
        create_parent_directory(test_path);
        create_parent_directory(schema_path);
        create_parent_directory(stats_path);

        save_dataset(train, train_path);
        save_dataset(test, test_path);

        save_schema(schema, schema_path);

        save_dataset_stats(
            dataset,
            train,
            test,
            schema,
            row_split,
            test_size,
            random_state,
            stats_path);

        std::cout << "Подготовка данных завершена\n"
                  << "Тип задачи: " << task_to_string(task) << '\n'
                  << "Целевой столбец: " << target << '\n'
                  << "Всего объектов: "
                  << dataset.get_num_rows() << '\n'
                  << "Train: " << train.get_num_rows() << '\n'
                  << "Test: " << test.get_num_rows() << '\n'
                  << "Признаков: "
                  << schema.feature_names.size() << '\n';

        if (task == Task::Classification)
        {
            std::cout << "Классов: "
                      << schema.classes.size() << '\n';
        }

        std::cout << "\nСохранённые файлы:\n"
                  << train_path << '\n'
                  << test_path << '\n'
                  << schema_path << '\n'
                  << stats_path << '\n';

        return 0;
    }
    catch (const cxxopts::exceptions::exception &e)
    {
        std::cerr << "Ошибка разбора аргументов: "
                  << e.what() << '\n';

        return 1;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Ошибка: " << e.what() << '\n';

        return 1;
    }
}