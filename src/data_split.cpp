#include "data_split.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace
{
    std::vector<std::vector<std::size_t>> group_indices(
        std::span<const double> y,
        Task task)
    {
        for (double value : y)
        {
            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    "Некорректное значение отклика");
            }
        }

        if (task == Task::Regression)
        {
            std::vector<std::size_t> indices(y.size());

            std::iota(indices.begin(), indices.end(), 0);

            return {std::move(indices)};
        }

        if (task != Task::Classification)
        {
            throw std::invalid_argument(
                "Неизвестный тип задачи");
        }

        std::map<double, std::vector<std::size_t>> by_class;

        for (std::size_t i = 0; i < y.size(); ++i)
        {
            by_class[y[i]].push_back(i);
        }

        std::vector<std::vector<std::size_t>> groups;

        groups.reserve(by_class.size());

        for (auto &entry : by_class)
        {
            groups.push_back(std::move(entry.second));
        }

        return groups;
    }
}

RowSplit train_test_split(
    std::span<const double> y,
    Task task,
    double test_size,
    std::uint32_t random_state)
{
    if (!(test_size > 0.0 && test_size < 1.0))
    {
        throw std::invalid_argument(
            "test_size должен находиться между 0 и 1");
    }

    const std::size_t n = y.size();

    const std::size_t test_rows = static_cast<std::size_t>(std::round(n * test_size));

    if (test_rows == 0 || test_rows >= n)
    {
        throw std::invalid_argument(
            "Одна из выборок получается пустой");
    }

    auto groups = group_indices(y, task);

    for (const auto &group : groups)
    {
        if (group.size() < 2)
        {
            throw std::invalid_argument(
                "Недостаточно объектов для разбиения");
        }
    }

    if (test_rows < groups.size() ||
        n - test_rows < groups.size())
    {
        throw std::invalid_argument(
            "Размер выборки не позволяет выполнить стратификацию");
    }

    std::vector<std::size_t> test_counts(groups.size(), 1);

    for (std::size_t allocated = groups.size();
         allocated < test_rows;
         ++allocated)
    {
        std::size_t best = groups.size();
        double best_deficit = 0.0;

        for (std::size_t i = 0; i < groups.size(); ++i)
        {
            if (test_counts[i] >= groups[i].size() - 1)
            {
                continue;
            }

            double ideal = groups[i].size() * test_size;

            double deficit = ideal - test_counts[i];

            if (best == groups.size() ||
                deficit > best_deficit)
            {
                best = i;
                best_deficit = deficit;
            }
        }

        if (best == groups.size())
        {
            throw std::runtime_error(
                "Не удалось распределить тестовые объекты");
        }

        ++test_counts[best];
    }

    std::mt19937 generator(random_state);

    RowSplit result;

    result.train.reserve(n - test_rows);
    result.holdout.reserve(test_rows);

    for (std::size_t i = 0; i < groups.size(); ++i)
    {
        auto &group = groups[i];

        std::shuffle(
            group.begin(),
            group.end(),
            generator);

        for (std::size_t j = 0; j < group.size(); ++j)
        {
            if (j < test_counts[i])
            {
                result.holdout.push_back(group[j]);
            }
            else
            {
                result.train.push_back(group[j]);
            }
        }
    }

    std::sort(result.train.begin(), result.train.end());

    std::sort(result.holdout.begin(), result.holdout.end());

    return result;
}

std::vector<RowSplit> make_folds(
    std::span<const double> y,
    Task task,
    std::size_t n_splits,
    std::uint32_t random_state)
{
    const std::size_t n = y.size();
 
    if (n_splits < 2 || n_splits > n)
    {
        throw std::invalid_argument(
            "Некорректное количество фолдов");
    }

    auto groups = group_indices(y, task);

    if (task == Task::Classification)
    {
        for (const auto &group : groups)
        {
            if (group.size() < n_splits)
            {
                throw std::invalid_argument(
                    "Недостаточно объектов класса. "
                    "Уменьшите количество фолдов");
            }
        }
    }

    std::mt19937 generator(random_state);

    std::vector<std::size_t> fold_of(n); // фолд -> объект

    std::size_t next_fold = 0;

    for (auto &group : groups)
    {
        std::shuffle(
            group.begin(),
            group.end(),
            generator);

        for (std::size_t index : group)
        {
            fold_of[index] = next_fold;

            next_fold = (next_fold + 1) % n_splits;
        }
    }

    std::vector<RowSplit> folds(n_splits);

    for (std::size_t f = 0; f < n_splits; ++f)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            if (fold_of[i] == f)
            {
                folds[f].holdout.push_back(i);
            }
            else
            {
                folds[f].train.push_back(i);
            }
        }
    }

    return folds;
}
