#include "model_factory.hpp"

#include "random_forest_classifier.hpp"
#include "random_forest_regressor.hpp"
#include "mlp_regressor.hpp"

#include <stdexcept>

std::unique_ptr<IModel> create_model(
    const ModelConfig &config)
{
    if (const auto *params =
            std::get_if<RandomForestParams>(&config.params))
    {
        switch (config.task)
        {
        case Task::Classification:
            return std::make_unique<RandomForestClassifier>(
                *params);

        case Task::Regression:
            return std::make_unique<RandomForestRegressor>(
                *params);
        }

        throw std::invalid_argument(
            "Неизвестный тип задачи");
    }

    if (const auto *params =
            std::get_if<MLPParams>(&config.params))
    {
        if (config.task != Task::Regression)
        {
            throw std::invalid_argument(
                "MLP поддерживает только задачи регрессии");
        }

        return std::make_unique<MLPRegressor>(*params);
    }

    throw std::logic_error(
        "Недопустимое состояние параметров модели");
}