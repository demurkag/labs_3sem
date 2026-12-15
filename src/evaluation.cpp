#include "evaluation.hpp"

#include <stdexcept>
#include <utility>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <cmath>

namespace
{
    std::string check_candidate(
        const RandomForestParams &params,
        std::size_t num_rows,
        std::size_t num_features)
    {
        if (params.max_samples.has_value())
        {
            if (!params.bootstrap)
            {
                return "max_samples несовместим с bootstrap=false";
            }

            if (*params.max_samples > num_rows)
            {
                return "max_samples превышает количество объектов";
            }
        }

        if (params.max_features.mode == FeatureMode::Count &&
            params.max_features.count > num_features)
        {
            return "max_features превышает количество признаков";
        }

        return "";
    }

    std::string check_candidate(const MLPParams &params)
    {
        if (params.hidden_layers == 0)
        {
            return "Количество скрытых слоёв должно быть положительным";
        }

        if (params.hidden_width == 0)
        {
            return "Ширина скрытых слоёв должна быть положительной";
        }

        if (params.epochs == 0)
        {
            return "Количество эпох должно быть положительным";
        }

        if (!std::isfinite(params.learning_rate) ||
            params.learning_rate <= 0.0)
        {
            return "Недопустимое значение learning_rate";
        }

        if (!std::isfinite(params.rho) ||
            params.rho < 0.0 ||
            params.rho >= 1.0)
        {
            return "Недопустимое значение rho";
        }

        if (!std::isfinite(params.epsilon) ||
            params.epsilon <= 0.0)
        {
            return "Недопустимое значение epsilon";
        }

        if (params.activation != Activation::ReLU &&
            params.activation != Activation::Sigmoid &&
            params.activation != Activation::Tanh)
        {
            return "Недопустимая функция активации";
        }

        return "";
    }

    std::string check_candidate(
        const ModelParams &params,
        std::size_t num_rows,
        std::size_t num_features)
    {
        if (const auto *rf =
                std::get_if<RandomForestParams>(&params))
        {
            return check_candidate(
                *rf,
                num_rows,
                num_features);
        }

        if (const auto *mlp =
                std::get_if<MLPParams>(&params))
        {
            return check_candidate(*mlp);
        }

        throw std::logic_error(
            "Недопустимое состояние параметров модели");
    }
}

TrainedModel train_model(
    const Dataset &train,
    const DatasetSchema &schema,
    const PreprocessingConfig &preprocessing_config,
    const ModelConfig &model_config)
{
    if (model_config.task != schema.task)
    {
        throw std::invalid_argument(
            "Тип задачи модели не совпадает со схемой");
    }

    validate_metric(
        model_config.scoring,
        model_config.task);

    Preprocessor preprocessor(
        schema,
        preprocessing_config);

    preprocessor.fit(train);

    auto X_train = preprocessor.transform(train);

    const std::string reason = check_candidate(
        model_config.params,
        train.get_num_rows(),
        X_train.feature_names.size());

    if (!reason.empty())
    {
        throw InvalidCandidate(reason);
    }

    auto y_train = extract_target(train, schema);

    auto model = create_model(model_config);

    model->fit(X_train.matrix, y_train);

    return TrainedModel{
        std::move(preprocessor),
        std::move(model)};
}

std::vector<double> predict_model(
    const TrainedModel &trained,
    const Dataset &dataset)
{
    auto X = trained.preprocessor.transform(dataset);

    return trained.model->predict(X.matrix);
}

EvaluationResult evaluate_model(
    const TrainedModel &trained,
    const Dataset &train,
    const Dataset &test,
    const DatasetSchema &schema)
{
    const auto y_train = extract_target(train, schema);
    const auto y_test = extract_target(test, schema);

    const auto train_predictions = predict_model(trained, train);

    const auto test_predictions = predict_model(trained, test);

    EvaluationResult result;

    for (Metric metric : metrics_for_task(schema.task))
    {
        const double train_score = calculate_metric(
            metric,
            y_train,
            train_predictions,
            schema.classes.size());

        const double test_score = calculate_metric(
            metric,
            y_test,
            test_predictions,
            schema.classes.size());

        result.metrics.push_back({metric,
                                  train_score,
                                  test_score});
    }

    result.test_targets = y_test;
    result.test_predictions = test_predictions;

    return result;
}

void save_metrics(
    const EvaluationResult &result,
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

    file << "metric,train,test\n";

    for (const auto &row : result.metrics)
    {
        file << metric_to_string(row.metric) << ','
             << row.train_score << ','
             << row.test_score << '\n';
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Ошибка сохранения метрик");
    }
}

void save_predictions(
    const EvaluationResult &result,
    const std::filesystem::path &filepath)
{
    if (result.test_targets.size() !=
        result.test_predictions.size())
    {
        throw std::invalid_argument(
            "Размеры откликов и предсказаний не совпадают");
    }

    std::ofstream file(filepath);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Не удалось открыть файл: " + filepath.string());
    }

    file.imbue(std::locale::classic());

    file << std::setprecision(
        std::numeric_limits<double>::max_digits10);

    file << "row_index,y_true,y_pred\n";

    for (std::size_t i = 0;
         i < result.test_targets.size();
         ++i)
    {
        file << i << ','
             << result.test_targets[i] << ','
             << result.test_predictions[i] << '\n';
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Ошибка сохранения предсказаний");
    }
}