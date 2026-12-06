#include "dataset_schema.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <stdexcept>
#include <utility>

using json = nlohmann::json;

Task parse_task(const std::string &name)
{
    if (name == "classification")
    {
        return Task::Classification;
    }

    if (name == "regression")
    {
        return Task::Regression;
    }

    throw std::invalid_argument(
        "Неизвестный тип задачи: " + name);
}

std::string task_to_string(Task task)
{
    switch (task)
    {
    case Task::Classification:
        return "classification";

    case Task::Regression:
        return "regression";
    }

    throw std::invalid_argument(
        "Некорректный тип задачи");
}

namespace
{
    std::vector<double> numeric_target(const Column &column)
    {
        if (!std::holds_alternative<NumericColumn>(column))
        {
            throw std::invalid_argument(
                "Ожидается числовой отклик");
        }

        const auto &values = std::get<NumericColumn>(column).values;

        std::vector<double> result;
        result.reserve(values.size());

        for (const auto &value : values)
        {
            if (!value.has_value() || !std::isfinite(*value))
            {
                throw std::runtime_error(
                    "Пропуск или неконечное значение отклика");
            }

            result.push_back(*value);
        }

        return result;
    }

    std::vector<std::string> classification_labels(const Column &column)
    {
        std::vector<std::string> result;

        if (std::holds_alternative<CategoricalColumn>(column))
        {
            const auto &values = std::get<CategoricalColumn>(column).values;

            result.reserve(values.size());

            for (const auto &value : values)
            {
                if (!value.has_value())
                {
                    throw std::runtime_error(
                        "Пропуск в целевом столбце");
                }

                result.push_back(*value);
            }
        }
        else
        {
            const auto values = numeric_target(column);

            result.reserve(values.size());

            for (double value : values)
            {
                result.push_back(
                    std::format("{}", value == 0.0 ? 0.0 : value));
            }
        }

        return result;
    }

    json feature_info_to_json(
        const FeatureInfo &info,
        std::size_t num_rows)
    {
        json j;

        if (std::holds_alternative<NumericFeatureInfo>(info))
        {
            const auto &numeric = std::get<NumericFeatureInfo>(info);

            j["type"] = "numeric";
            j["missing_count"] = numeric.missing_count;

            const bool has_values = numeric.missing_count < num_rows;

            j["min"] = has_values ? json(numeric.min) : json(nullptr);
            j["max"] = has_values ? json(numeric.max) : json(nullptr);
            j["mean"] = has_values ? json(numeric.mean) : json(nullptr);
            j["variance"] = has_values ? json(numeric.variance) : json(nullptr);
            j["median"] = has_values ? json(numeric.median) : json(nullptr);
            j["q05"] = has_values ? json(numeric.q05) : json(nullptr);
            j["q25"] = has_values ? json(numeric.q25) : json(nullptr);
            j["q75"] = has_values ? json(numeric.q75) : json(nullptr);
            j["q95"] = has_values ? json(numeric.q95) : json(nullptr);
        }
        else
        {
            const auto &categorical = std::get<CategoricalFeatureInfo>(info);

            j["type"] = "categorical";
            j["missing_count"] = categorical.missing_count;
            j["categories"] = categorical.categories;
            j["frequencies"] = categorical.frequencies;
        }

        return j;
    }

    json dataset_stats_to_json(
        const Dataset &dataset,
        const DatasetSchema &schema)
    {
        const DatasetInfo info = dataset.analyze();

        const std::size_t num_rows = dataset.get_num_rows();

        json j;

        j["num_rows"] = num_rows;
        j["num_columns"] = dataset.get_feature_names().size();
        j["num_features"] = schema.feature_names.size();

        j["features"] = json::object();

        std::size_t total_missing = 0;

        for (const auto &name : schema.feature_names)
        {
            json feature = feature_info_to_json(
                info.at(name),
                num_rows);

            total_missing += feature.at("missing_count").get<std::size_t>();

            j["features"][name] = std::move(feature);
        }

        j["total_feature_missing"] = total_missing;

        j["target"] = feature_info_to_json(
            info.at(schema.target),
            num_rows);

        j["target"]["name"] = schema.target;

        if (schema.task == Task::Classification)
        {
            const auto y = extract_target(dataset, schema);

            std::vector<std::size_t> counts(
                schema.classes.size(), 0);

            for (double label : y)
            {
                ++counts.at(static_cast<std::size_t>(label));
            }

            j["target"]["class_distribution"] = json::array();

            for (std::size_t i = 0; i < schema.classes.size(); ++i)
            {
                j["target"]["class_distribution"].push_back({{"label", schema.classes[i]},
                                                             {"code", i},
                                                             {"count", counts[i]},
                                                             {"fraction",
                                                              static_cast<double>(counts[i]) / num_rows}});
            }
        }

        return j;
    }
}

void save_dataset_stats(
    const Dataset &dataset,
    const Dataset &train,
    const Dataset &test,
    const DatasetSchema &schema,
    const RowSplit &split,
    double test_size,
    std::uint32_t random_state,
    const std::filesystem::path &filepath)
{
    json j;

    j["task"] = task_to_string(schema.task);
    j["target"] = schema.target;

    j["split"] = {
        {"test_size", test_size},
        {"random_state", random_state},
        {"stratified", schema.task == Task::Classification},
        {"train_rows", train.get_num_rows()},
        {"test_rows", test.get_num_rows()},
        {"train_indices", split.train},
        {"test_indices", split.holdout}};

    j["all"] = dataset_stats_to_json(dataset, schema);
    j["train"] = dataset_stats_to_json(train, schema);
    j["test"] = dataset_stats_to_json(test, schema);

    std::ofstream file(filepath);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Не удалось открыть файл: " + filepath.string());
    }

    file << j.dump(4) << '\n';

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Ошибка записи статистик: " + filepath.string());
    }
}

DatasetSchema make_schema(
    const Dataset &dataset,
    Task task,
    const std::string &target,
    const std::unordered_set<std::string> &excluded_columns)
{
    DatasetSchema schema;

    schema.task = task;
    schema.target = target;
    schema.column_order = dataset.get_feature_names();

    const auto &columns = dataset.get_columns();

    if (dataset.get_num_rows() == 0)
    {
        throw std::invalid_argument("Датасет пуст");
    }

    if (!columns.contains(target))
    {
        throw std::invalid_argument(
            "Целевой столбец не найден: " + target);
    }

    for (const auto &name : excluded_columns)
    {
        if (!columns.contains(name))
        {
            throw std::invalid_argument(
                "Исключаемый столбец не найден: " + name);
        }
    }

    for (const auto &name : schema.column_order)
    {
        const Column &column = columns.at(name);

        if (std::holds_alternative<NumericColumn>(column))
        {
            schema.column_types.emplace(
                name, ColumnType::Numeric);
        }
        else
        {
            schema.column_types.emplace(
                name, ColumnType::Categorical);
        }

        if (name != target && !excluded_columns.contains(name))
        {
            schema.feature_names.push_back(name);
        }
    }

    if (schema.feature_names.empty())
    {
        throw std::invalid_argument(
            "Не осталось признаков для обучения");
    }

    if (task == Task::Classification)
    {
        schema.classes = classification_labels(columns.at(target));

        std::sort(schema.classes.begin(), schema.classes.end());

        schema.classes.erase(
            std::unique(
                schema.classes.begin(),
                schema.classes.end()),
            schema.classes.end());
    }
    else if (task == Task::Regression)
    {
        numeric_target(columns.at(target));
    }
    else
    {
        throw std::invalid_argument("Неизвестный тип задачи");
    }

    return schema;
}

void save_schema(
    const DatasetSchema &schema,
    const std::filesystem::path &filepath)
{
    json j;

    j["task"] = task_to_string(schema.task);
    j["target"] = schema.target;
    j["feature_names"] = schema.feature_names;
    j["classes"] = schema.classes;

    j["columns"] = json::array();

    for (const auto &name : schema.column_order)
    {
        const ColumnType type = schema.column_types.at(name);

        j["columns"].push_back({{"name", name},
                                {"type", type == ColumnType::Numeric
                                             ? "numeric"
                                             : "categorical"}});
    }

    std::ofstream file(filepath);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Не удалось открыть файл: " + filepath.string());
    }

    file << j.dump(4) << '\n';

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Ошибка записи схемы: " + filepath.string());
    }
}

DatasetSchema load_schema(const std::filesystem::path &filepath)
{
    std::ifstream file(filepath);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Не удалось открыть файл: " + filepath.string());
    }

    json j;
    file >> j;

    DatasetSchema schema;

    schema.task = parse_task(j.at("task").get<std::string>());

    schema.target = j.at("target").get<std::string>();

    if (!j.at("feature_names").is_array() ||
        !j.at("classes").is_array() ||
        !j.at("columns").is_array())
    {
        throw std::runtime_error(
            "Некорректная структура схемы");
    }

    schema.feature_names =
        j.at("feature_names").get<std::vector<std::string>>();

    schema.classes = j.at("classes").get<std::vector<std::string>>();

    for (const auto &column : j.at("columns"))
    {
        std::string name = column.at("name").get<std::string>();

        std::string type_name = column.at("type").get<std::string>();

        ColumnType type;

        if (type_name == "numeric")
        {
            type = ColumnType::Numeric;
        }
        else if (type_name == "categorical")
        {
            type = ColumnType::Categorical;
        }
        else
        {
            throw std::runtime_error(
                "Неизвестный тип столбца: " + type_name);
        }

        if (name.empty() || schema.column_types.contains(name))
        {
            throw std::runtime_error(
                "Пустое или повторяющееся имя столбца");
        }

        schema.column_order.push_back(name);
        schema.column_types.emplace(name, type);
    }

    if (!schema.column_types.contains(schema.target))
    {
        throw std::runtime_error(
            "Целевой столбец отсутствует в схеме");
    }

    if (schema.feature_names.empty())
    {
        throw std::runtime_error(
            "В схеме нет признаков");
    }

    std::unordered_set<std::string> unique_features;

    for (const auto &name : schema.feature_names)
    {
        if (!schema.column_types.contains(name) ||
            name == schema.target ||
            !unique_features.insert(name).second)
        {
            throw std::runtime_error(
                "Некорректный признак: " + name);
        }
    }

    std::vector<std::string> expected_order;

    for (const auto &name : schema.column_order)
    {
        if (unique_features.contains(name))
        {
            expected_order.push_back(name);
        }
    }

    if (expected_order != schema.feature_names)
    {
        throw std::runtime_error(
            "Нарушен порядок признаков");
    }

    if (schema.task == Task::Classification)
    {
        if (schema.classes.empty() ||
            !std::is_sorted(
                schema.classes.begin(),
                schema.classes.end()) ||
            std::adjacent_find(
                schema.classes.begin(),
                schema.classes.end()) != schema.classes.end())
        {
            throw std::runtime_error(
                "Некорректный список классов");
        }
    }
    else
    {
        if (!schema.classes.empty() ||
            schema.column_types.at(schema.target) !=
                ColumnType::Numeric)
        {
            throw std::runtime_error(
                "Некорректная схема регрессии");
        }
    }

    return schema;
}

Dataset load_prepared_dataset(
    const std::filesystem::path &filepath,
    const DatasetSchema &schema)
{
    if (schema.column_types.empty())
    {
        throw std::invalid_argument(
            "Схема датасета пуста");
    }

    Dataset dataset = load_dataset(
        filepath,
        ',',
        "",
        schema.column_types);

    if (dataset.get_feature_names() != schema.column_order)
    {
        throw std::runtime_error(
            "Порядок столбцов не соответствует схеме");
    }

    if (dataset.get_num_rows() == 0)
    {
        throw std::runtime_error(
            "Загруженный датасет пуст");
    }

    return dataset;
}

std::vector<double> extract_target(
    const Dataset &dataset,
    const DatasetSchema &schema)
{
    const Column &column = dataset.get_columns().at(schema.target);

    if (schema.task == Task::Regression)
    {
        return numeric_target(column);
    }

    const auto labels = classification_labels(column);

    std::vector<double> result;

    result.reserve(labels.size());

    for (const auto &label : labels)
    {
        auto it = std::find(
            schema.classes.begin(),
            schema.classes.end(),
            label);

        if (it == schema.classes.end())
        {
            throw std::runtime_error(
                "Неизвестный класс: " + label);
        }

        double code = static_cast<double>(
            std::distance(schema.classes.begin(), it));

        result.push_back(code);
    }

    return result;
}
