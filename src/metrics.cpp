#include "metrics.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

Metric parse_metric(const std::string &name)
{
    if (name == "mse")
        return Metric::MSE;

    if (name == "mae")
        return Metric::MAE;

    if (name == "r2")
        return Metric::R2;

    if (name == "accuracy")
        return Metric::Accuracy;

    if (name == "precision")
        return Metric::Precision;

    if (name == "recall")
        return Metric::Recall;

    if (name == "f1")
        return Metric::F1;

    throw std::invalid_argument(
        "Неизвестная метрика: " + name);
}

std::string metric_to_string(Metric metric)
{
    switch (metric)
    {
    case Metric::MSE:
        return "mse";

    case Metric::MAE:
        return "mae";

    case Metric::R2:
        return "r2";

    case Metric::Accuracy:
        return "accuracy";

    case Metric::Precision:
        return "precision";

    case Metric::Recall:
        return "recall";

    case Metric::F1:
        return "f1";
    }

    throw std::invalid_argument("Неизвестная метрика");
}

bool is_maximized(Metric metric)
{
    switch (metric)
    {
    case Metric::MSE:
    case Metric::MAE:
        return false;

    case Metric::R2:
    case Metric::Accuracy:
    case Metric::Precision:
    case Metric::Recall:
    case Metric::F1:
        return true;
    }

    throw std::invalid_argument("Неизвестная метрика");
}

std::vector<Metric> metrics_for_task(Task task)
{
    switch (task)
    {
    case Task::Regression:
        return {
            Metric::MSE,
            Metric::MAE,
            Metric::R2};

    case Task::Classification:
        return {
            Metric::Accuracy,
            Metric::Precision,
            Metric::Recall,
            Metric::F1};
    }

    throw std::invalid_argument("Неизвестный тип задачи");
}

void validate_metric(Metric metric, Task task)
{
    const auto metrics = metrics_for_task(task);

    if (std::find(
            metrics.begin(),
            metrics.end(),
            metric) == metrics.end())
    {
        throw std::invalid_argument(
            "Метрика несовместима с типом задачи");
    }
}

namespace
{
    void validate_inputs(
        std::span<const double> y_true,
        std::span<const double> y_pred)
    {
        if (y_true.empty() ||
            y_true.size() != y_pred.size())
        {
            throw std::invalid_argument(
                "Некорректные размеры входов метрики");
        }

        for (std::size_t i = 0; i < y_true.size(); ++i)
        {
            if (!std::isfinite(y_true[i]) ||
                !std::isfinite(y_pred[i]))
            {
                throw std::invalid_argument(
                    "Неконечное значение при вычислении метрики");
            }
        }
    }

    double mse(
        std::span<const double> y_true,
        std::span<const double> y_pred)
    {
        long double sum = 0.0L;

        for (std::size_t i = 0; i < y_true.size(); ++i)
        {
            long double error =
                static_cast<long double>(y_true[i]) - y_pred[i];

            sum += error * error;
        }

        return static_cast<double>(sum / y_true.size());
    }

    double mae(
        std::span<const double> y_true,
        std::span<const double> y_pred)
    {
        long double sum = 0.0L;

        for (std::size_t i = 0; i < y_true.size(); ++i)
        {
            long double error =
                static_cast<long double>(y_true[i]) - y_pred[i];

            sum += std::abs(error);
        }

        return static_cast<double>(sum / y_true.size());
    }

    double r2(
        std::span<const double> y_true,
        std::span<const double> y_pred)
    {
        if (y_true.size() < 2)
        {
            throw std::invalid_argument(
                "Для R2 необходимо минимум два объекта");
        }

        bool constant = true;

        for (double value : y_true)
        {
            if (value != y_true.front())
            {
                constant = false;
                break;
            }
        }

        if (constant)
        {
            return std::equal(
                       y_true.begin(),
                       y_true.end(),
                       y_pred.begin())
                       ? 1.0
                       : 0.0;
        }

        const long double mean =
            std::accumulate(
                y_true.begin(),
                y_true.end(),
                0.0L) /
            y_true.size();

        long double ss_res = 0.0L;
        long double ss_tot = 0.0L;

        for (std::size_t i = 0; i < y_true.size(); ++i)
        {
            long double residual =
                static_cast<long double>(y_true[i]) - y_pred[i];

            long double deviation = y_true[i] - mean;

            ss_res += residual * residual;
            ss_tot += deviation * deviation;
        }

        return static_cast<double>(
            1.0L - ss_res / ss_tot);
    }

    std::size_t class_index(
        double label,
        std::size_t num_classes)
    {
        if (!std::isfinite(label) ||
            label < 0.0 ||
            std::floor(label) != label ||
            label >= static_cast<double>(num_classes))
        {
            throw std::invalid_argument(
                "Некорректный код класса");
        }

        return static_cast<std::size_t>(label);
    }

    double safe_divide(double numerator, double denominator)
    {
        if (denominator == 0.0)
        {
            return 0.0;
        }

        return numerator / denominator;
    }

    double classification_metric(
        Metric metric,
        std::span<const double> y_true,
        std::span<const double> y_pred,
        std::size_t num_classes)
    {
        if (num_classes == 0)
        {
            throw std::invalid_argument(
                "Не указано количество классов");
        }

        std::vector<std::size_t> tp(num_classes, 0);
        std::vector<std::size_t> fp(num_classes, 0);
        std::vector<std::size_t> fn(num_classes, 0);

        std::size_t correct = 0;

        for (std::size_t i = 0; i < y_true.size(); ++i)
        {
            std::size_t actual =
                class_index(y_true[i], num_classes);

            std::size_t predicted =
                class_index(y_pred[i], num_classes);

            if (actual == predicted)
            {
                ++correct;
                ++tp[actual];
            }
            else
            {
                ++fp[predicted];
                ++fn[actual];
            }
        }

        if (metric == Metric::Accuracy)
        {
            return static_cast<double>(correct) / y_true.size();
        }

        double sum = 0.0;

        for (std::size_t c = 0; c < num_classes; ++c)
        {
            double precision = safe_divide(
                tp[c],
                tp[c] + fp[c]);

            double recall = safe_divide(
                tp[c],
                tp[c] + fn[c]);

            double f1 = safe_divide(
                2.0 * precision * recall,
                precision + recall);

            switch (metric)
            {
            case Metric::Precision:
                sum += precision;
                break;

            case Metric::Recall:
                sum += recall;
                break;

            case Metric::F1:
                sum += f1;
                break;

            default:
                throw std::invalid_argument(
                    "Некорректная метрика классификации");
            }
        }

        return sum / num_classes;
    }
}

double calculate_metric(
    Metric metric,
    std::span<const double> y_true,
    std::span<const double> y_pred,
    std::size_t num_classes)
{
    validate_inputs(y_true, y_pred);

    double score;

    switch (metric)
    {
    case Metric::MSE:
        score = mse(y_true, y_pred);
        break;

    case Metric::MAE:
        score = mae(y_true, y_pred);
        break;

    case Metric::R2:
        score = r2(y_true, y_pred);
        break;

    case Metric::Accuracy:
    case Metric::Precision:
    case Metric::Recall:
    case Metric::F1:
        score = classification_metric(
            metric,
            y_true,
            y_pred,
            num_classes);
        break;

    default:
        throw std::invalid_argument(
            "Неизвестная метрика");
    }

    if (!std::isfinite(score))
    {
        throw std::runtime_error(
            "Получено неконечное значение метрики");
    }

    return score;
}