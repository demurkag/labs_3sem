#include <iostream>
#include <iomanip>
#include <vector>

#include "matrix.hpp"
#include "mlp_regressor.hpp"

int main()
{
    Matrix features(6, 2, Layout::RowMajor);

    features.data() = {
        -1.0, -1.0,
        -1.0, 1.0,
        1.0, -1.0,
        1.0, 1.0,
        0.0, -0.5,
        0.5, 0.0};

    std::vector<double> target{
        0.4, -0.6, 0.8, -0.3, -0.7, 0.9};

    MLPParams params;
    params.hidden_layers = 2;
    params.hidden_width = 32;
    params.activation = Activation::Tanh;
    params.epochs = 10000;
    params.learning_rate = 0.0001;
    params.rho = 0.9;
    params.epsilon = 1e-8;
    params.random_state = 42;

    MLPRegressor model(params);

    model.fit(features, target);

    const auto &history = model.loss_history();

    std::cout << std::scientific << std::setprecision(10);

    std::cout << "История обучения:\n";

    for (std::size_t i = 0; i < history.size(); ++i)
    {
        if (i == 0 || (i + 1) % 100 == 0)
        {
            std::cout << "Эпоха " << i + 1
                      << ": MSE = " << history[i] << '\n';
        }
    }

    auto predictions = model.predict(features);

    std::cout << "\nРезультаты предсказания:\n";

    for (std::size_t i = 0; i < target.size(); ++i)
    {
        std::cout << "Объект " << i + 1
                  << ": ответ = " << target[i]
                  << ", предсказание = " << predictions[i]
                  << '\n';
    }

    std::cout << "\nИтоговая MSE: "
              << history.back() << '\n';

    return 0;
}