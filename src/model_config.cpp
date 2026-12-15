#include "model_config.hpp"
#include "dataset_schema.hpp"
#include "json.hpp"

#include <fstream>
#include <limits>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <cmath>
#include <utility>

using json = nlohmann::json;

namespace
{
    std::size_t read_size(
        const json &value,
        const std::string &name,
        std::size_t minimum = 1)
    {
        if (!value.is_number_integer())
        {
            throw std::invalid_argument(
                "Параметр должен быть целым числом: " + name);
        }

        if (!value.is_number_unsigned() &&
            value.get<std::int64_t>() < 0)
        {
            throw std::invalid_argument(
                "Отрицательное значение параметра: " + name);
        }

        const auto number = value.get<std::uint64_t>();

        if (number < minimum ||
            number > std::numeric_limits<std::size_t>::max())
        {
            throw std::invalid_argument(
                "Недопустимое значение параметра: " + name);
        }

        return static_cast<std::size_t>(number);
    }

    double read_real(
        const json &value,
        const std::string &name)
    {
        if (!value.is_number())
        {
            throw std::invalid_argument(
                "Параметр должен быть числом: " + name);
        }

        const double number = value.get<double>();

        if (!std::isfinite(number))
        {
            throw std::invalid_argument(
                "Неконечное значение параметра: " + name);
        }
        return number;
    }

    void apply_param(
        RandomForestParams &params,
        const std::string &name,
        const json &value)
    {
        if (name == "n_estimators")
        {
            params.n_estimators = read_size(value, name);
        }
        else if (name == "max_depth")
        {
            if (value.is_null())
                params.max_depth = std::nullopt;
            else
                params.max_depth = read_size(value, name);
        }
        else if (name == "max_samples")
        {
            if (value.is_null())
                params.max_samples = std::nullopt;
            else
                params.max_samples = read_size(value, name);
        }
        else if (name == "min_samples_split")
        {
            params.min_samples_split = read_size(value, name, 2);
        }
        else if (name == "min_samples_leaf")
        {
            params.min_samples_leaf = read_size(value, name);
        }
        else if (name == "n_jobs")
        {
            params.n_jobs = read_size(value, name);
        }
        else if (name == "bootstrap")
        {
            params.bootstrap = value.get<bool>();
        }
        else if (name == "random_state")
        {
            const auto seed = read_size(value, name, 0);

            if (seed > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::invalid_argument(
                    "Слишком большое значение random_state");
            }

            params.random_state = static_cast<std::uint32_t>(seed);
        }
        else if (name == "max_features")
        {
            if (value == "all")
            {
                params.max_features = {FeatureMode::All, 1};
            }
            else if (value == "sqrt")
            {
                params.max_features = {FeatureMode::Sqrt, 1};
            }
            else
            {
                params.max_features = {
                    FeatureMode::Count,
                    read_size(value, name)};
            }
        }
        else
        {
            throw std::invalid_argument(
                "Неизвестный параметр модели: " + name);
        }
    }

    void apply_param(
        MLPParams &params,
        const std::string &name,
        const json &value)
    {
        if (name == "hidden_layers")
        {
            params.hidden_layers = read_size(value, name);
        }
        else if (name == "hidden_width")
        {
            params.hidden_width = read_size(value, name);
        }
        else if (name == "epochs")
        {
            params.epochs = read_size(value, name);
        }
        else if (name == "learning_rate")
        {
            params.learning_rate = read_real(value, name);
        }
        else if (name == "rho")
        {
            params.rho = read_real(value, name);
        }
        else if (name == "epsilon")
        {
            params.epsilon = read_real(value, name);
        }
        else if (name == "random_state")
        {
            const auto seed = read_size(value, name, 0);

            if (seed > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::invalid_argument(
                    "Слишком большое значение random_state");
            }

            params.random_state = static_cast<std::uint32_t>(seed);
        }
        else if (name == "activation")
        {
            const auto activation = value.get<std::string>();

            if (activation == "relu")
            {
                params.activation = Activation::ReLU;
            }
            else if (activation == "sigmoid")
            {
                params.activation = Activation::Sigmoid;
            }
            else if (activation == "tanh")
            {
                params.activation = Activation::Tanh;
            }
            else
            {
                throw std::invalid_argument(
                    "Неизвестная функция активации: " + activation);
            }
        }
        else
        {
            throw std::invalid_argument(
                "Неизвестный параметр модели: " + name);
        }
    }

    void apply_param(
        ModelParams &params,
        const std::string &name,
        const json &value)
    {
        if (auto *rf = std::get_if<RandomForestParams>(&params))
        {
            apply_param(*rf, name, value);
        }
        else if (auto *mlp = std::get_if<MLPParams>(&params))
        {
            apply_param(*mlp, name, value);
        }
        else
        {
            throw std::logic_error(
                "Недопустимое состояние параметров модели");
        }
    }

    ModelConfig model_from_json(const json &j)
    {
        ModelConfig config;

        config.task = parse_task(j.at("task").get<std::string>());

        config.scoring = parse_metric(j.at("scoring").get<std::string>());

        validate_metric(config.scoring, config.task);

        const auto &model = j.at("model");
        const auto type = model.at("type").get<std::string>();

        if (type == "random_forest")
        {
            config.params = RandomForestParams{};
        }
        else if (type == "mlp")
        {
            if (config.task != Task::Regression)
            {
                throw std::invalid_argument(
                    "MLP поддерживает только задачи регрессии");
            }

            config.params = MLPParams{};
        }
        else
        {
            throw std::invalid_argument(
                "Неподдерживаемый тип модели: " + type);
        }

        const auto &params = model.at("params");

        if (!params.is_object())
        {
            throw std::invalid_argument(
                "model.params должен быть JSON-объектом");
        }

        for (const auto &[name, value] : params.items())
        {
            apply_param(config.params, name, value);
        }

        return config;
    }

    json model_to_json(const ModelConfig &config)
    {
        json j;
        json params;

        j["task"] = task_to_string(config.task);
        j["scoring"] = metric_to_string(config.scoring);

        if (const auto *p =
                std::get_if<RandomForestParams>(&config.params))
        {
            j["model"]["type"] = "random_forest";

            params["n_estimators"] = p->n_estimators;
            params["bootstrap"] = p->bootstrap;
            params["min_samples_split"] = p->min_samples_split;
            params["min_samples_leaf"] = p->min_samples_leaf;
            params["random_state"] = p->random_state;
            params["n_jobs"] = p->n_jobs;

            params["max_depth"] = p->max_depth.has_value()
                                      ? json(*p->max_depth)
                                      : json(nullptr);

            params["max_samples"] = p->max_samples.has_value()
                                        ? json(*p->max_samples)
                                        : json(nullptr);

            switch (p->max_features.mode)
            {
            case FeatureMode::All:
                params["max_features"] = "all";
                break;

            case FeatureMode::Sqrt:
                params["max_features"] = "sqrt";
                break;

            case FeatureMode::Count:
                params["max_features"] = p->max_features.count;
                break;

            default:
                throw std::invalid_argument(
                    "Неизвестный режим max_features");
            }
        }
        else if (const auto *p =
                     std::get_if<MLPParams>(&config.params))
        {
            j["model"]["type"] = "mlp";

            params["hidden_layers"] = p->hidden_layers;
            params["hidden_width"] = p->hidden_width;
            params["activation"] = activation_to_string(p->activation);
            params["epochs"] = p->epochs;
            params["learning_rate"] = p->learning_rate;
            params["rho"] = p->rho;
            params["epsilon"] = p->epsilon;
            params["random_state"] = p->random_state;
        }
        else
        {
            throw std::logic_error(
                "Недопустимое состояние параметров модели");
        }

        j["model"]["params"] = std::move(params);

        return j;
    }

    std::int64_t read_integer(
        const json &value,
        const std::string &name)
    {
        if (!value.is_number_integer())
        {
            throw std::invalid_argument(
                "Ожидалось целое число: " + name);
        }

        if (value.is_number_unsigned() &&
            value.get<std::uint64_t>() >
                static_cast<std::uint64_t>(
                    std::numeric_limits<std::int64_t>::max()))
        {
            throw std::invalid_argument(
                "Слишком большое целое число: " + name);
        }

        return value.get<std::int64_t>();
    }

    SearchValue read_search_value(const json &value)
    {
        if (value.is_null())
            return nullptr;

        if (value.is_boolean())
            return value.get<bool>();

        if (value.is_number_unsigned())
            return value.get<std::uint64_t>();

        if (value.is_number_integer())
            return value.get<std::int64_t>();

        if (value.is_number_float())
        {
            double number = value.get<double>();

            if (!std::isfinite(number))
            {
                throw std::invalid_argument(
                    "Неконечное значение параметра");
            }

            return number;
        }

        if (value.is_string())
            return value.get<std::string>();

        throw std::invalid_argument(
            "Неподдерживаемый тип значения параметра");
    }

    std::vector<SearchValue> read_values(const json &spec)
    {
        if (!spec.is_object())
        {
            throw std::invalid_argument(
                "Описание множества должно быть объектом");
        }

        if (spec.contains("values"))
        {
            const auto &items = spec.at("values");

            if (spec.size() != 1 ||
                !items.is_array() ||
                items.empty())
            {
                throw std::invalid_argument(
                    "Некорректное описание values");
            }

            std::vector<SearchValue> values;

            for (const auto &value : items)
            {
                values.push_back(read_search_value(value));
            }

            return values;
        }

        if (spec.contains("step"))
        {
            if (spec.size() != 3 ||
                !spec.contains("start") ||
                !spec.contains("stop"))
            {
                throw std::invalid_argument(
                    "Некорректное описание целого диапазона");
            }

            return make_integer_values(
                read_integer(spec.at("start"), "start"),
                read_integer(spec.at("stop"), "stop"),
                read_integer(spec.at("step"), "step"));
        }

        if (spec.contains("count"))
        {
            if (spec.size() != 4 ||
                !spec.contains("start") ||
                !spec.contains("stop") ||
                !spec.contains("scale"))
            {
                throw std::invalid_argument(
                    "Некорректное описание вещественного диапазона");
            }

            if (!spec.at("start").is_number() ||
                !spec.at("stop").is_number())
            {
                throw std::invalid_argument(
                    "Границы диапазона должны быть числами");
            }

            const std::string scale = spec.at("scale").get<std::string>();

            if (scale != "linear" && scale != "log")
            {
                throw std::invalid_argument(
                    "Неизвестный масштаб диапазона: " + scale);
            }

            return make_real_values(
                spec.at("start").get<double>(),
                spec.at("stop").get<double>(),
                read_size(spec.at("count"), "count", 2),
                scale == "log");
        }

        throw std::invalid_argument(
            "Неизвестный формат множества значений");
    }
}

ModelConfig load_model_config(
    const std::filesystem::path &filepath)
{
    std::ifstream file(filepath);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Не удалось открыть конфиг: " + filepath.string());
    }

    json j;
    file >> j;

    if (j.contains("cv") || j.contains("search"))
    {
        throw std::invalid_argument(
            "Ожидалась конкретная конфигурация модели");
    }

    return model_from_json(j);
}

void save_model_config(
    const ModelConfig &config,
    const std::filesystem::path &filepath)
{
    json j = model_to_json(config);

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
            "Ошибка сохранения конфигурации");
    }
}

std::vector<SearchValue> make_integer_values(
    std::int64_t start,
    std::int64_t stop,
    std::int64_t step)
{
    if (start > stop || step <= 0)
    {
        throw std::invalid_argument(
            "Некорректный целочисленный диапазон");
    }

    std::vector<SearchValue> values;

    for (std::int64_t current = start;;)
    {
        values.emplace_back(current);

        if (current > std::numeric_limits<std::int64_t>::max() - step)
        {
            break;
        }

        if (current + step > stop)
        {
            break;
        }

        current += step;
    }

    return values;
}

std::vector<SearchValue> make_real_values(
    double start,
    double stop,
    std::size_t count,
    bool logarithmic)
{
    if (!std::isfinite(start) ||
        !std::isfinite(stop) ||
        start > stop ||
        count < 2)
    {
        throw std::invalid_argument(
            "Некорректный вещественный диапазон");
    }

    if (logarithmic && (start <= 0.0 || stop <= 0.0))
    {
        throw std::invalid_argument(
            "Границы log-диапазона должны быть положительными");
    }

    std::vector<SearchValue> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i)
    {
        double value;

        if (i == 0 || start == stop)
        {
            value = start;
        }
        else if (i == count - 1)
        {
            value = stop;
        }
        else
        {
            const double t =
                static_cast<double>(i) /
                static_cast<double>(count - 1);

            if (logarithmic)
            {
                value = std::exp(
                    std::lerp(
                        std::log(start),
                        std::log(stop),
                        t));
            }
            else
            {
                value = std::lerp(start, stop, t);
            }
        }

        if (!std::isfinite(value))
        {
            throw std::runtime_error(
                "Неконечное значение диапазона");
        }

        values.emplace_back(value);
    }

    return values;
}

SearchConfig load_search_config(
    const std::filesystem::path &filepath)
{
    std::ifstream file(filepath);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Не удалось открыть конфиг поиска: " + filepath.string());
    }

    json j;
    file >> j;

    SearchConfig config;

    config.model = model_from_json(j);

    const auto &cv = j.at("cv");

    config.n_splits = read_size(
        cv.at("n_splits"),
        "n_splits",
        2);

    const auto seed = read_size(
        cv.at("random_state"),
        "cv.random_state",
        0);

    if (seed > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument(
            "Слишком большое значение cv.random_state");
    }

    config.random_state = static_cast<std::uint32_t>(seed);

    const auto &search = j.at("search");

    if (search.at("method").get<std::string>() != "grid")
    {
        throw std::invalid_argument(
            "Поддерживается только grid search");
    }

    const auto &parameters = search.at("parameters");

    if (!parameters.is_object())
    {
        throw std::invalid_argument(
            "search.parameters должен быть объектом");
    }

    for (const auto &[name, spec] : parameters.items())
    {
        config.parameters.emplace(
            name,
            read_values(spec));
    }

    return config;
}

std::vector<ModelConfig> generate_candidates(
    const SearchConfig &config)
{
    std::vector<ModelConfig> candidates = {config.model};

    for (const auto &[name, values] : config.parameters)
    {
        if (values.empty())
        {
            throw std::invalid_argument(
                "Пустое множество значений: " + name);
        }

        std::vector<ModelConfig> next;

        if (values.size() > next.max_size() / candidates.size())
        {
            throw std::length_error(
                "Слишком большое пространство поиска");
        }

        next.reserve(candidates.size() * values.size());

        for (const auto &candidate : candidates)
        {
            for (const auto &value : values)
            {
                ModelConfig new_candidate = candidate;

                const json json_value = std::visit(
                    [](const auto &v) -> json
                    {
                        return json(v);
                    },
                    value);

                apply_param(
                    new_candidate.params,
                    name,
                    json_value);

                next.push_back(
                    std::move(new_candidate));
            }
        }

        candidates = std::move(next);
    }

    return candidates;
}