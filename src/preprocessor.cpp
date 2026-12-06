#include "preprocessor.hpp"
#include "json.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <utility>

using json = nlohmann::json;

Preprocessor::Preprocessor(
    const DatasetSchema &schema,
    const PreprocessingConfig &config)
    : schema_(schema),
      config_(config)
{
}

Dataset Preprocessor::select_features(
    const Dataset &dataset) const
{
    Dataset features;

    if (dataset.get_num_rows() == 0)
    {
        throw std::invalid_argument(
            "Пустой датасет для предобработки");
    }

    if (schema_.feature_names.empty())
    {
        throw std::invalid_argument(
            "Не выбраны признаки");
    }

    const auto &columns = dataset.get_columns();

    for (const auto &name : schema_.feature_names)
    {
        if (!columns.contains(name))
        {
            throw std::invalid_argument(
                "Отсутствует признак: " + name);
        }

        const Column &column = columns.at(name);

        const ColumnType type = schema_.column_types.at(name);

        if (type == ColumnType::Numeric)
        {
            if (!std::holds_alternative<NumericColumn>(column))
            {
                throw std::invalid_argument(
                    "Неверный тип признака: " + name);
            }

            const auto &numeric = std::get<NumericColumn>(column);

            for (const auto &value : numeric.values)
            {
                if (value.has_value() &&
                    !std::isfinite(*value))
                {
                    throw std::invalid_argument(
                        "Неконечное значение признака: " + name);
                }
            }
        }
        else
        {
            if (!std::holds_alternative<CategoricalColumn>(column))
            {
                throw std::invalid_argument(
                    "Неверный тип признака: " + name);
            }

            const auto &categorical = std::get<CategoricalColumn>(column);

            for (const auto &value : categorical.values)
            {
                if (value.has_value() &&
                    *value == "__MISSING__")
                {
                    throw std::invalid_argument(
                        "Зарезервированная категория __MISSING__: " + name);
                }
            }
        }

        features.add_column(name, column);
    }

    return features;
}

void Preprocessor::fit(const Dataset &train)
{
    Dataset features = select_features(train);

    DatasetInfo info = features.analyze();

    features.impute(info, config_.imputation);

    auto transformed = features.transform(
        info,
        config_.scaling,
        config_.encoding);

    info_ = std::move(info);

    feature_names_ = std::move(transformed.feature_names);

    fitted_ = true;
}

TransformedDataset Preprocessor::transform(
    const Dataset &dataset) const
{
    if (!fitted_)
    {
        throw std::logic_error(
            "Необходимо сначала вызвать fit()");
    }

    Dataset features = select_features(dataset);

    features.impute(info_, config_.imputation);

    auto result = features.transform(
        info_,
        config_.scaling,
        config_.encoding);

    if (result.feature_names != feature_names_)
    {
        throw std::runtime_error(
            "Изменился порядок выходных признаков");
    }

    return result;
}

PreprocessingConfig load_preprocessing_config(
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

    PreprocessingConfig config;

    const auto &numeric = j.at("numeric");
    const auto &categorical = j.at("categorical");

    const std::string imputation =
        numeric.at("imputation").get<std::string>();

    const std::string scaling =
        numeric.at("scaling").get<std::string>();

    const std::string encoding =
        categorical.at("encoding").get<std::string>();

    const std::string cat_imputation =
        categorical.at("imputation").get<std::string>();

    if (imputation == "mean")
        config.imputation = NumericImputation::Mean;
    else if (imputation == "median")
        config.imputation = NumericImputation::Median;
    else if (imputation == "zero")
        config.imputation = NumericImputation::Zero;
    else
        throw std::invalid_argument(
            "Неизвестная стратегия imputation: " + imputation);

    if (scaling == "none")
        config.scaling = Scaling::None;
    else if (scaling == "minmax")
        config.scaling = Scaling::MinMax;
    else if (scaling == "standard")
        config.scaling = Scaling::Standard;
    else if (scaling == "robust")
        config.scaling = Scaling::Robust;
    else
        throw std::invalid_argument(
            "Неизвестная стратегия scaling: " + scaling);

    if (encoding == "onehot")
        config.encoding = Encoding::OneHot;
    else if (encoding == "ordinal")
        config.encoding = Encoding::Ordinal;
    else
        throw std::invalid_argument(
            "Неизвестная стратегия encoding: " + encoding);

    if (cat_imputation != "missing_token")
    {
        throw std::invalid_argument(
            "Неизвестная стратегия categorical imputation: " + cat_imputation);
    }

    return config;
}