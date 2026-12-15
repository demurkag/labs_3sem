#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "imodel.hpp"
#include "dense_layer.hpp"
#include "mlp_params.hpp"

/**
 * @brief Многослойный перцептрон для решения
 * задачи регрессии.
 */
class MLPRegressor : public IRegressor
{
private:
    MLPParams params_;
    std::vector<DenseLayer> layers_;
    std::vector<double> loss_history_;

    std::size_t input_size_ = 0;
    bool is_fitted_ = false;

    double predict_one(
        std::span<const double> input) const;

public:
    explicit MLPRegressor(const MLPParams &params);

    /**
     * @brief Обучает нейронную сеть.
     */
    void fit(
        const Matrix &features,
        std::span<const double> target) override;

    /**
     * @brief Вычисляет предсказания для объектов.
     */
    std::vector<double> predict(
        const Matrix &features) const override;

    /**
     * @brief Возвращает историю функции потерь
     * на обучающей выборке по эпохам.
     */
    const std::vector<double> &loss_history() const;
};