#include "model_factory.hpp"

#include "random_forest_classifier.hpp"
#include "random_forest_regressor.hpp"

#include <stdexcept>

std::unique_ptr<IModel> create_model(
    const ModelConfig &config)
{
    switch (config.task)
    {
        case Task::Classification:
            return std::make_unique<RandomForestClassifier>(
                config.params);

        case Task::Regression:
            return std::make_unique<RandomForestRegressor>(
                config.params);
    }

    throw std::invalid_argument(
        "Неизвестный тип задачи");
}