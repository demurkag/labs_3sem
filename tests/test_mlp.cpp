#include "activation.hpp"
#include "dense_layer.hpp"
#include "mlp_regressor.hpp"
#include "rmsprop.hpp"
#include "numerical_divergence.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NDEBUG
#error "MLP tests require active assert checks"
#endif

namespace
{
    bool almost_equal(double a, double b, double tolerance = 1e-10)
    {
        return std::isfinite(a) && std::isfinite(b) &&
               std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
    }

    void assert_vectors_equal(std::span<const double> actual,
                              std::span<const double> expected)
    {
        assert(actual.size() == expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
            assert(almost_equal(actual[i], expected[i]));
    }

    template <class Exception, class Function>
    void assert_throws(Function action)
    {
        bool caught = false;
        try { action(); }
        catch (const Exception &) { caught = true; }
        assert(caught);
    }

    void test_activation_values_and_derivatives()
    {
        assert(activate(-2, Activation::ReLU) == 0);
        assert(activate(0, Activation::ReLU) == 0);
        assert(activate(2, Activation::ReLU) == 2);
        assert(activation_derivative_from_output(activate(-2, Activation::ReLU), Activation::ReLU) == 0);
        assert(activation_derivative_from_output(activate(2, Activation::ReLU), Activation::ReLU) == 1);
        assert(almost_equal(activate(0, Activation::Sigmoid), 0.5));
        assert(almost_equal(activate(std::log(3.0), Activation::Sigmoid), 0.75));
        assert(almost_equal(activate(-std::log(3.0), Activation::Sigmoid), 0.25));
        assert(almost_equal(activation_derivative_from_output(0.75, Activation::Sigmoid), 0.1875));
        assert(activate(0, Activation::Tanh) == 0);
        assert(almost_equal(activate(std::log(3.0), Activation::Tanh), 0.8));
        assert(almost_equal(activate(-std::log(3.0), Activation::Tanh), -0.8));
        assert(almost_equal(activation_derivative_from_output(0.8, Activation::Tanh), 0.36));
        for (double x : {-2.0, -0.4, 0.4, 2.0})
        {
            assert(activate(x, Activation::Linear) == x);
            assert(activation_derivative_from_output(x, Activation::Linear) == 1);
            for (auto activation : {Activation::ReLU, Activation::Sigmoid, Activation::Tanh, Activation::Linear})
            {
                // Центральная разность O(h^2); ReLU проверяется вдали от нуля.
                constexpr double h = 1e-6;
                const double numerical = (activate(x + h, activation) - activate(x - h, activation)) / (2 * h);
                const double analytical = activation_derivative_from_output(activate(x, activation), activation);
                assert(almost_equal(analytical, numerical, 1e-7));
            }
        }
    }

    void test_sigmoid_stability()
    {
        for (double x : {-std::numeric_limits<double>::max(), -1000.0, -40.0,
                         40.0, 1000.0, std::numeric_limits<double>::max()})
        {
            const double a = activate(x, Activation::Sigmoid);
            assert(std::isfinite(a) && a >= 0 && a <= 1);
            const double derivative = activation_derivative_from_output(a, Activation::Sigmoid);
            assert(std::isfinite(derivative) && derivative >= 0 && derivative <= 0.25);
        }
        assert(activate(1000, Activation::Sigmoid) == 1);
        assert(activate(-1000, Activation::Sigmoid) == 0);
        // Отрицательная ветвь не должна преждевременно округляться в ноль.
        assert(activate(-40, Activation::Sigmoid) > 0);
    }

    LayerGradients zero_gradients()
    {
        return {Matrix(2, 3, Layout::RowMajor), std::vector<double>(2, 0), {}};
    }

    void shift_parameters(DenseLayer &layer, const LayerGradients &direction, double magnitude)
    {
        // При rho=0, epsilon=1 и g=+/-1 шаг RMSprop равен -/+magnitude.
        // Копии слоя возмущаются только через публичный API; закрытые поля не читаются.
        MLPParams params;
        params.rho = 0;
        params.epsilon = 1;
        params.learning_rate = 2 * magnitude;
        RMSprop optimizer(3, 2, params);
        layer.apply_gradients(direction, optimizer);
    }

    void test_dense_forward()
    {
        std::mt19937 rng(31);
        DenseLayer layer(3, 2, Activation::Linear, rng);
        const std::vector<double> zero(3, 0), x{0.25, -0.5, 0.75};
        assert_vectors_equal(layer.forward(zero), std::vector<double>(2, 0));
        std::vector<double> expected(2, 0);
        // Столбцы линейного отображения наблюдаются на базисных векторах.
        for (std::size_t j = 0; j < x.size(); ++j)
        {
            auto basis = zero;
            basis[j] = 1;
            const auto column = layer.forward(basis);
            assert(column.size() == 2);
            for (std::size_t i = 0; i < expected.size(); ++i)
                expected[i] += column[i] * x[j];
        }
        assert_vectors_equal(layer.forward(x), expected);

        auto direction = zero_gradients();
        direction.biases = {-1, 1};
        shift_parameters(layer, direction, 0.5);
        expected[0] += 0.5;
        expected[1] -= 0.5;
        assert_vectors_equal(layer.forward(x), expected);
    }

    double objective(const DenseLayer &layer, std::span<const double> input,
                     std::span<const double> upstream)
    {
        const auto output = layer.forward(input);
        return std::inner_product(output.begin(), output.end(), upstream.begin(), 0.0);
    }

    void test_dense_gradients()
    {
        const std::vector<double> input{0.2, -0.3, 0.4}, upstream{0.7, -1.1};
        constexpr double h = 1e-6;
        for (auto activation : {Activation::ReLU, Activation::Sigmoid, Activation::Tanh, Activation::Linear})
        {
            std::mt19937 rng(19);
            DenseLayer layer(3, 2, activation, rng);
            if (activation == Activation::ReLU)
            {
                auto direction = zero_gradients();
                direction.biases = {-1, 1};
                shift_parameters(layer, direction, 3);
            }
            const auto output = layer.forward(input);
            if (activation == Activation::ReLU)
            {
                // Активная и неактивная ветви, с запасом к излому больше h.
                assert(output[0] > 1 && output[1] == 0);
            }
            const auto gradients = layer.backward(input, output, upstream);
            assert(gradients.weights.rows() == 2 && gradients.weights.cols() == 3);
            assert(gradients.biases.size() == 2 && gradients.input.size() == 3);
            for (std::size_t j = 0; j < input.size(); ++j)
            {
                auto plus = input, minus = input;
                plus[j] += h;
                minus[j] -= h;
                const double numerical = (objective(layer, plus, upstream) - objective(layer, minus, upstream)) / (2 * h);
                assert(almost_equal(gradients.input[j], numerical, 1e-7));
            }
            for (std::size_t i = 0; i < output.size(); ++i)
            {
                for (std::size_t j = 0; j <= input.size(); ++j)
                {
                    auto direction = zero_gradients();
                    if (j == input.size()) direction.biases[i] = -1;
                    else direction.weights(i, j) = -1;
                    auto plus = layer, minus = layer;
                    shift_parameters(plus, direction, h);
                    if (j == input.size()) direction.biases[i] = 1;
                    else direction.weights(i, j) = 1;
                    shift_parameters(minus, direction, h);
                    const double numerical = (objective(plus, input, upstream) - objective(minus, input, upstream)) / (2 * h);
                    const double analytical = j == input.size() ? gradients.biases[i] : gradients.weights(i, j);
                    assert(almost_equal(analytical, numerical, 1e-7));
                }
            }
        }
    }

    template <class Function>
    std::string assert_diverges(Function action)
    {
        std::string reason;
        try { action(); }
        catch (const NumericalDivergence &e) { reason = e.what(); }
        assert(!reason.empty());
        return reason;
    }

    void test_dense_forward_overflow()
    {
        const double maximum = std::numeric_limits<double>::max();
        for (auto activation : {Activation::Linear, Activation::ReLU, Activation::Tanh, Activation::Sigmoid})
        {
            std::mt19937 rng(42);
            DenseLayer layer(2, 1, activation, rng);
            MLPParams params;
            params.learning_rate = maximum / 2;
            params.rho = 0;
            params.epsilon = 1;
            RMSprop optimizer(2, 1, params);
            LayerGradients direction{Matrix(1, 2, Layout::RowMajor), {0}, {}};
            direction.weights(0, 0) = direction.weights(0, 1) = -1;
            // Каждый вес увеличивается на maximum/4; начальные веса порядка единицы
            // не влияют на результат округления. Инкапсуляция слоя сохраняется.
            layer.apply_gradients(direction, optimizer);
            const auto safe = layer.forward(std::vector<double>{1, 1});
            assert(safe.size() == 1 && std::isfinite(safe[0]));
            // Оба произведения 3*maximum/4 конечны, а их сумма переполняется.
            // Tanh/Sigmoid не должны скрывать бесконечность насыщением активации.
            const auto reason = assert_diverges([&] { layer.forward(std::vector<double>{3, 3}); });
            assert(reason.find("взвешенная сумма") != std::string::npos);
        }
    }

    void test_dense_backward_overflow()
    {
        const double maximum = std::numeric_limits<double>::max();
        std::mt19937 rng(42);
        DenseLayer layer(1, 1, Activation::Linear, rng);
        const std::vector<double> input{8}, upstream{maximum / 4};
        const auto output = layer.forward(input);
        assert(std::isfinite(output[0]));
        // delta конечна; delta*input = 2*maximum переполняет градиент веса.
        // Начальный |weight| < sqrt(3), поэтому градиент входа остаётся конечным.
        const auto weight_reason = assert_diverges([&] { layer.backward(input, output, upstream); });
        assert(weight_reason.find("градиента") != std::string::npos);

        MLPParams params;
        params.learning_rate = maximum / 2;
        params.rho = 0;
        params.epsilon = 1;
        RMSprop optimizer(1, 1, params);
        LayerGradients direction{Matrix(1, 1, Layout::RowMajor), {0}, {}};
        direction.weights(0, 0) = -1;
        layer.apply_gradients(direction, optimizer);
        const std::vector<double> zero{0}, large_upstream{8};
        const auto zero_output = layer.forward(zero);
        assert(zero_output[0] == 0);
        // Градиент веса равен нулю; weight*delta переполняет только градиент входа.
        const auto input_reason = assert_diverges([&] { layer.backward(zero, zero_output, large_upstream); });
        assert(input_reason.find("градиента") != std::string::npos);
    }

    void test_dense_invalid_dimensions()
    {
        std::mt19937 rng(42);
        assert_throws<std::invalid_argument>([&] { DenseLayer layer(0, 2, Activation::Tanh, rng); });
        assert_throws<std::invalid_argument>([&] { DenseLayer layer(3, 0, Activation::Tanh, rng); });
        DenseLayer layer(3, 2, Activation::Tanh, rng);
        const std::vector<double> x(3, 1), y(2, 1), empty;
        for (const auto &bad : {empty, std::vector<double>(2), std::vector<double>(4)})
        {
            assert_throws<std::invalid_argument>([&] { layer.forward(bad); });
            assert_throws<std::invalid_argument>([&] { layer.backward(bad, y, y); });
        }
        for (const auto &bad : {empty, std::vector<double>(1), std::vector<double>(3)})
        {
            assert_throws<std::invalid_argument>([&] { layer.backward(x, bad, y); });
            assert_throws<std::invalid_argument>([&] { layer.backward(x, y, bad); });
        }
        MLPParams params;
        RMSprop optimizer(3, 2, params);
        auto bad = zero_gradients();
        bad.weights = Matrix(3, 2, Layout::RowMajor);
        assert_throws<std::invalid_argument>([&] { layer.apply_gradients(bad, optimizer); });
        bad = zero_gradients();
        bad.biases.resize(1);
        assert_throws<std::invalid_argument>([&] { layer.apply_gradients(bad, optimizer); });
    }

    void test_rmsprop_steps_and_independent_accumulators()
    {
        // lr=0.1, rho=0.5, epsilon=0.5; целые градиенты дают v1=(2,0,8,0.5),
        // v2=(1,2,4.5,4.75), v3=(2.5,3,2.25,2.375).
        MLPParams params;
        params.learning_rate = 0.1;
        params.rho = 0.5;
        params.epsilon = 0.5;
        for (auto layout : {Layout::RowMajor, Layout::ColumnMajor})
        {
            Matrix weights(1, 3, layout), gradients(1, 3, layout);
            weights(0, 0) = 1; weights(0, 1) = -2; weights(0, 2) = 3;
            std::vector<double> biases{0.5};
            RMSprop optimizer(3, 1, params);
            const std::array<std::array<double, 4>, 3> steps{{{2, 0, -4, 1}, {0, 2, 1, -3}, {-2, -2, 0, 0}}};
            const std::array<std::array<double, 4>, 3> squares{{{2, 0, 8, 0.5}, {1, 2, 4.5, 4.75}, {2.5, 3, 2.25, 2.375}}};
            std::array<double, 4> expected{1, -2, 3, 0.5};
            for (std::size_t step = 0; step < steps.size(); ++step)
            {
                for (std::size_t j = 0; j < 3; ++j) gradients(0, j) = steps[step][j];
                const std::vector<double> bias_gradient{steps[step][3]};
                optimizer.step(weights, biases, gradients, bias_gradient);
                for (std::size_t j = 0; j < expected.size(); ++j)
                {
                    expected[j] -= 0.1 * steps[step][j] / (std::sqrt(squares[step][j]) + 0.5);
                    assert(almost_equal(j == 3 ? biases[0] : weights(0, j), expected[j], 1e-12));
                }
            }
        }
    }

    void test_rmsprop_invalid_arguments()
    {
        MLPParams params;
        assert_throws<std::invalid_argument>([&] { RMSprop optimizer(0, 2, params); });
        assert_throws<std::invalid_argument>([&] { RMSprop optimizer(2, 0, params); });
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        for (double MLPParams::*field : {&MLPParams::learning_rate, &MLPParams::epsilon, &MLPParams::rho})
        {
            for (double value : {-1.0, nan, inf, -inf})
            {
                auto bad = params;
                bad.*field = value;
                assert_throws<std::invalid_argument>([&] { RMSprop optimizer(3, 2, bad); });
            }
        }
        for (double MLPParams::*field : {&MLPParams::learning_rate, &MLPParams::epsilon})
        {
            auto bad = params;
            bad.*field = 0;
            assert_throws<std::invalid_argument>([&] { RMSprop optimizer(3, 2, bad); });
        }
        params.rho = 1;
        assert_throws<std::invalid_argument>([&] { RMSprop optimizer(3, 2, params); });
        params.rho = 0; // Допустимая нижняя граница.
        RMSprop optimizer(3, 2, params);
        Matrix weights(2, 3, Layout::RowMajor), gradients(2, 3, Layout::RowMajor);
        std::vector<double> biases(2, 0), bias_gradients(2, 1);
        for (const auto &bad : {Matrix(3, 2, Layout::RowMajor), Matrix(1, 3, Layout::RowMajor), Matrix()})
        {
            auto bad_weights = bad;
            assert_throws<std::invalid_argument>([&] { optimizer.step(bad_weights, biases, gradients, bias_gradients); });
            assert_throws<std::invalid_argument>([&] { optimizer.step(weights, biases, bad, bias_gradients); });
        }
        for (auto bad : {std::vector<double>(), std::vector<double>(1), std::vector<double>(3)})
        {
            assert_throws<std::invalid_argument>([&] { optimizer.step(weights, bad, gradients, bias_gradients); });
            assert_throws<std::invalid_argument>([&] { optimizer.step(weights, biases, gradients, bad); });
        }
        assert_vectors_equal(weights.data(), std::vector<double>(6, 0));
        assert_vectors_equal(biases, std::vector<double>(2, 0));
    }

    void test_rmsprop_independent_neurons()
    {
        MLPParams params;
        params.learning_rate = 0.1;
        params.rho = 0.5;
        params.epsilon = 0.5;
        RMSprop optimizer(1, 2, params);
        Matrix weights(2, 1, Layout::RowMajor), gradients(2, 1, Layout::RowMajor);
        std::vector<double> biases(2, 0), bias_gradients(2, 0);
        gradients(0, 0) = 2;
        bias_gradients[0] = -4;
        optimizer.step(weights, biases, gradients, bias_gradients);
        assert(weights(1, 0) == 0 && biases[1] == 0);
        const double first_weight = weights(0, 0), first_bias = biases[0];
        gradients(0, 0) = 0;
        bias_gradients[0] = 0;
        gradients(1, 0) = 2;
        bias_gradients[1] = -4;
        optimizer.step(weights, biases, gradients, bias_gradients);
        assert(almost_equal(weights(1, 0), -0.2 / (std::sqrt(2.0) + 0.5), 1e-12));
        assert(almost_equal(biases[1], 0.4 / (std::sqrt(8.0) + 0.5), 1e-12));
        assert(weights(0, 0) == first_weight && biases[0] == first_bias);
    }

    void test_rmsprop_accumulator_overflow()
    {
        for (bool bias : {false, true})
        {
            MLPParams params;
            params.rho = 0.5;
            RMSprop optimizer(1, 1, params);
            Matrix weights(1, 1, Layout::RowMajor), gradients(1, 1, Layout::RowMajor);
            std::vector<double> biases{0}, bias_gradients{0};
            // Все аргументы конечны, но 0.5 * (1e200)^2 не представимо в double.
            if (bias) bias_gradients[0] = 1e200;
            else gradients(0, 0) = 1e200;
            const auto reason = assert_diverges([&] { optimizer.step(weights, biases, gradients, bias_gradients); });
            assert(reason.find("накопителя RMSprop") != std::string::npos);
        }
    }

    void test_rmsprop_parameter_overflow()
    {
        const double maximum = std::numeric_limits<double>::max();
        for (bool bias : {false, true})
        {
            MLPParams params;
            params.learning_rate = maximum / 2;
            params.rho = 0;
            params.epsilon = 1;
            RMSprop optimizer(1, 1, params);
            Matrix weights(1, 1, Layout::RowMajor), gradients(1, 1, Layout::RowMajor);
            std::vector<double> biases{0}, bias_gradients{0};
            if (bias)
            {
                biases[0] = -maximum;
                bias_gradients[0] = 1;
            }
            else
            {
                weights(0, 0) = -maximum;
                gradients(0, 0) = 1;
            }
            // Накопитель равен 1, шаг maximum/4 конечен; переполняется вычитание.
            const auto reason = assert_diverges([&] { optimizer.step(weights, biases, gradients, bias_gradients); });
            assert(reason.find("параметра") != std::string::npos);
        }
    }

    MLPParams small_params()
    {
        MLPParams params;
        params.hidden_layers = 1;
        params.hidden_width = 8;
        params.activation = Activation::Tanh;
        // Меньший шаг ограничивает колебания RMSprop возле минимума.
        params.epochs = 3000;
        params.learning_rate = 0.0003;
        params.random_state = 42;
        return params;
    }

    Matrix training_features(Layout layout = Layout::RowMajor)
    {
        Matrix x(9, 2, layout);
        for (std::size_t i = 0; i < x.rows(); ++i)
        {
            x(i, 0) = (static_cast<double>(i) - 4) / 4;
            x(i, 1) = (static_cast<double>((i * 3) % 7) - 3) / 4;
        }
        return x;
    }

    std::vector<double> training_target(const Matrix &x)
    {
        std::vector<double> y(x.rows());
        for (std::size_t i = 0; i < y.size(); ++i)
            y[i] = 0.5 * x(i, 0) - 0.25 * x(i, 1) + 0.1;
        return y;
    }

    double mse(std::span<const double> actual, std::span<const double> expected)
    {
        assert(actual.size() == expected.size() && !actual.empty());
        double result = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            const double error = actual[i] - expected[i];
            result += error * error;
        }
        return result / actual.size();
    }

    void test_mlp_training_and_history()
    {
        const auto x = training_features();
        const auto y = training_target(x);
        auto params = small_params();
        MLPRegressor model(params);
        assert(model.loss_history().empty());
        model.fit(x, y);
        const auto prediction = model.predict(x);
        const auto &history = model.loss_history();
        assert(prediction.size() == x.rows());
        assert(history.size() == params.epochs);
        for (double loss : history) assert(std::isfinite(loss) && loss >= 0);
        std::cout << "MLP training MSE: " << history.front() << " -> " << history.back() << std::endl;
        // Требуется RMSE <0.01; монотонность эпох не требуется.
        assert(history.back() < history.front() * 0.1);
        assert(mse(prediction, y) < 1e-4);
        assert(almost_equal(history.back(), mse(prediction, y), 1e-12));
        auto one_epoch = params;
        one_epoch.epochs = 1;
        MLPRegressor initial(one_epoch);
        initial.fit(x, y);
        assert(almost_equal(history.front(), initial.loss_history().back(), 1e-12));
        assert_vectors_equal(model.predict(x), prediction); // predict не меняет модель.
        assert(model.loss_history().size() == params.epochs);
    }

    void test_mlp_reproducibility_refit_and_layouts()
    {
        const auto row = training_features();
        const auto column = training_features(Layout::ColumnMajor);
        const auto y = training_target(row);
        auto params = small_params();
        params.epochs = 20; // Здесь проверяется состояние, а не сходимость.
        MLPRegressor first(params), second(params), other_layout(params);
        first.fit(row, y);
        second.fit(row, y);
        other_layout.fit(column, y);
        const auto expected = first.predict(row);
        const auto history = first.loss_history();
        // В одном окружении одинаковые seed и данные дают одинаковые операции.
        assert(expected == second.predict(row));
        assert(history == second.loss_history());
        assert_vectors_equal(first.predict(column), expected);
        assert_vectors_equal(other_layout.predict(row), expected);
        assert_vectors_equal(other_layout.loss_history(), history);
        first.fit(row, y);
        assert(first.predict(row) == expected && first.loss_history() == history);

        // Новый fit меняет размер входа и заменяет историю, включая состояние RMSprop.
        Matrix new_x(4, 1, Layout::ColumnMajor);
        const std::vector<double> new_y(4, -0.3);
        for (std::size_t i = 0; i < 4; ++i) new_x(i, 0) = static_cast<double>(i) / 4;
        first.fit(new_x, new_y);
        MLPRegressor fresh(params);
        fresh.fit(new_x, new_y);
        assert(first.predict(new_x) == fresh.predict(new_x));
        assert(first.loss_history() == fresh.loss_history());
        assert(first.loss_history().size() == params.epochs);
        assert_throws<std::invalid_argument>([&] { first.predict(row); });
        assert(first.predict(Matrix(0, 1, Layout::RowMajor)).empty());
    }

    void test_mlp_training_divergence()
    {
        auto params = small_params();
        params.hidden_width = 1;
        params.activation = Activation::ReLU;
        params.epochs = 2;
        params.learning_rate = std::numeric_limits<double>::max();
        Matrix x(2, 1, Layout::RowMajor);
        const std::vector<double> y(2, 2);
        MLPRegressor model(params);
        // Нулевые входы и смещения дают нулевой прогноз при любых начальных весах.
        // Градиенты скрытого слоя равны нулю, градиент выходного смещения равен -4;
        // learning_rate * (-4) переполняется на первом обновлении.
        const auto reason = assert_diverges([&] { model.fit(x, y); });
        assert(reason.find("параметра") != std::string::npos);
        assert(model.loss_history().empty());
        assert_throws<std::logic_error>([&] { model.predict(x); });

        params.learning_rate = 0.001;
        MLPRegressor loss_derivative(params);
        const std::vector<double> huge_target(2, std::numeric_limits<double>::max());
        // Прогноз равен нулю; 2*(0-maximum) переполняется до обновления весов.
        const auto derivative_reason = assert_diverges([&] { loss_derivative.fit(x, huge_target); });
        assert(derivative_reason.find("производная функции потерь") != std::string::npos);
        assert(loss_derivative.loss_history().empty());
        assert_throws<std::logic_error>([&] { loss_derivative.predict(x); });
    }

    void test_invalid_arguments_remain_invalid()
    {
        const double maximum = std::numeric_limits<double>::max();
        std::mt19937 rng(42);
        DenseLayer layer(1, 1, Activation::Linear, rng);
        const std::vector<double> bad_size{maximum, maximum}, one{maximum};
        // Проверка размеров должна предшествовать вычислениям с большими числами.
        assert_throws<std::invalid_argument>([&] { layer.forward(bad_size); });
        assert_throws<std::invalid_argument>([&] { layer.backward(bad_size, one, one); });
        assert_throws<std::invalid_argument>([&] { layer.backward(one, one, bad_size); });
        MLPParams params;
        RMSprop optimizer(1, 1, params);
        Matrix weights(1, 1, Layout::RowMajor), bad_gradients(1, 2, Layout::RowMajor);
        std::fill(bad_gradients.data().begin(), bad_gradients.data().end(), maximum);
        std::vector<double> biases{0};
        assert_throws<std::invalid_argument>([&] { optimizer.step(weights, biases, bad_gradients, one); });

        params.epochs = 1;
        params.learning_rate = maximum;
        MLPRegressor model(params);
        const Matrix x(2, 1, Layout::RowMajor);
        const std::vector<double> y(2, 2);
        assert_throws<std::invalid_argument>([&] { model.fit(x, one); });
        for (double value : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()})
        {
            auto bad_x = x;
            bad_x(0, 0) = value;
            auto bad_y = y;
            bad_y[0] = value;
            assert_throws<std::invalid_argument>([&] { model.fit(bad_x, y); });
            assert_throws<std::invalid_argument>([&] { model.fit(x, bad_y); });
        }
    }

    void test_mlp_invalid_data_and_state()
    {
        const auto x = training_features();
        const auto y = training_target(x);
        auto params = small_params();
        params.epochs = 2;
        MLPRegressor model(params);
        assert_throws<std::logic_error>([&] { model.predict(x); });
        const std::vector<double> empty;
        for (const auto &bad : {Matrix(), Matrix(0, 2, Layout::RowMajor), Matrix(9, 0, Layout::RowMajor)})
            assert_throws<std::invalid_argument>([&] { model.fit(bad, empty); });
        for (const auto &bad : {empty, std::vector<double>(8), std::vector<double>(10)})
            assert_throws<std::invalid_argument>([&] { model.fit(x, bad); });
        for (double value : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()})
        {
            auto bad_x = x;
            bad_x(1, 1) = value;
            auto bad_y = y;
            bad_y[1] = value;
            model.fit(x, y);
            const auto before = model.predict(x);
            assert_throws<std::invalid_argument>([&] { model.predict(bad_x); });
            assert(model.predict(x) == before);
            assert_throws<std::invalid_argument>([&] { model.fit(bad_x, y); });
            assert(model.loss_history().empty());
            assert_throws<std::logic_error>([&] { model.predict(x); });
            model.fit(x, y);
            assert_throws<std::invalid_argument>([&] { model.fit(x, bad_y); });
            assert(model.loss_history().empty());
            assert_throws<std::logic_error>([&] { model.predict(x); });
        }
        model.fit(x, y);
        assert_throws<std::invalid_argument>([&] { model.predict(Matrix(1, 1, Layout::RowMajor)); });
        assert_throws<std::invalid_argument>([&] { model.predict(Matrix(1, 3, Layout::RowMajor)); });
        for (auto field : {&MLPParams::hidden_layers, &MLPParams::hidden_width, &MLPParams::epochs})
        {
            auto bad = params;
            bad.*field = 0;
            assert_throws<std::invalid_argument>([&] { MLPRegressor invalid(bad); });
        }
        params.activation = Activation::Linear;
        assert_throws<std::invalid_argument>([&] { MLPRegressor invalid(params); });
    }
}

int main()
{
    test_activation_values_and_derivatives();
    test_sigmoid_stability();
    test_dense_forward();
    test_dense_gradients();
    test_dense_invalid_dimensions();
    test_dense_forward_overflow();
    test_dense_backward_overflow();
    test_rmsprop_steps_and_independent_accumulators();
    test_rmsprop_invalid_arguments();
    test_rmsprop_independent_neurons();
    test_rmsprop_accumulator_overflow();
    test_rmsprop_parameter_overflow();
    test_mlp_training_and_history();
    test_mlp_reproducibility_refit_and_layouts();
    test_mlp_invalid_data_and_state();
    test_mlp_training_divergence();
    test_invalid_arguments_remain_invalid();
    std::cout << "MLP tests passed\n";
}
