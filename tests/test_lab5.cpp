#include "evaluation.hpp"
#include "feature_importance.hpp"
#include "search.hpp"
#include "json.hpp"
#include "mlp_regressor.hpp"
#include "numerical_divergence.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#ifdef NDEBUG
#error "Lab 5 tests require active assert checks"
#endif

using json = nlohmann::json;

namespace
{
    bool almost_equal(double a, double b)
    {
        return std::isfinite(a) && std::isfinite(b) &&
               std::abs(a - b) <= 1e-10 * std::max({1.0, std::abs(a), std::abs(b)});
    }

    template <class Exception, class Function>
    void assert_throws(Function action)
    {
        bool caught = false;
        try { action(); }
        catch (const Exception &) { caught = true; }
        assert(caught);
    }

    NumericColumn numbers(std::initializer_list<std::optional<double>> values)
    {
        return NumericColumn{values};
    }

    CategoricalColumn categories(std::initializer_list<std::optional<std::string>> values)
    {
        return CategoricalColumn{values};
    }

    void assert_datasets_equal(const Dataset &a, const Dataset &b)
    {
        assert(a.get_feature_names() == b.get_feature_names());
        assert(a.get_num_rows() == b.get_num_rows());
        for (const auto &name : a.get_feature_names())
        {
            const auto &left = a.get_columns().at(name);
            const auto &right = b.get_columns().at(name);
            assert(left.index() == right.index());
            if (std::holds_alternative<NumericColumn>(left))
                assert(std::get<NumericColumn>(left).values == std::get<NumericColumn>(right).values);
            else
                assert(std::get<CategoricalColumn>(left).values == std::get<CategoricalColumn>(right).values);
        }
    }

    void assert_matrices_equal(const Matrix &a, const Matrix &b)
    {
        assert(a.rows() == b.rows() && a.cols() == b.cols());
        for (std::size_t i = 0; i < a.rows(); ++i)
            for (std::size_t j = 0; j < a.cols(); ++j)
                assert(almost_equal(a(i, j), b(i, j)));
    }

    // CTest запускает тест из каталога сборки; каждый запуск создаёт свой каталог.
    // Пользовательские данные и файлы предыдущих запусков не удаляются.
    std::filesystem::path output_directory(const std::string &suite)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        auto path = std::filesystem::current_path() /
                    ("lab5-" + suite + "-" + std::to_string(stamp));
        assert(std::filesystem::create_directory(path));
        return path;
    }

    void write_text(const std::filesystem::path &path, const std::string &text)
    {
        std::ofstream file(path);
        file << text;
        file.close();
        assert(file);
    }

    json read_json(const std::filesystem::path &path)
    {
        std::ifstream file(path);
        assert(file.is_open());
        json result;
        file >> result;
        return result;
    }

    double number_at(const Dataset &table, const std::string &name, std::size_t row)
    {
        const auto &value = std::get<NumericColumn>(table.get_columns().at(name)).values.at(row);
        assert(value.has_value() && std::isfinite(*value));
        return *value;
    }

    const std::string &category_at(const Dataset &table, const std::string &name, std::size_t row)
    {
        const auto &value = std::get<CategoricalColumn>(table.get_columns().at(name)).values.at(row);
        assert(value.has_value());
        return *value;
    }

    Dataset small_regression()
    {
        Dataset data;
        data.add_column("x", numbers({0, 1, 2, 3, 4, 5}));
        data.add_column("target", numbers({0, 0, 0, 6, 6, 6}));
        return data;
    }

    ModelConfig small_config(Task task = Task::Regression)
    {
        ModelConfig config;
        config.task = task;
        config.scoring = task == Task::Regression ? Metric::MSE : Metric::F1;
        auto &params = std::get<RandomForestParams>(config.params);
        params.n_estimators = 2;
        params.bootstrap = false;
        params.random_state = 42;
        params.n_jobs = 2;
        return config;
    }

    void test_raw_roundtrip(const std::filesystem::path &dir)
    {
        Dataset data;
        data.add_column("id", numbers({30, 10, 20}));
        data.add_column("code", categories({"001", "NA", std::nullopt}));
        data.add_column("empty", numbers({std::nullopt, std::nullopt, std::nullopt}));
        data.add_column("value", numbers({0.1, std::nullopt, -1.25}));
        data.add_column("target", categories({"z", "a", "z"}));
        const auto schema = make_schema(data, Task::Classification, "target", {"id"});
        assert((schema.classes == std::vector<std::string>{"a", "z"}));
        save_dataset(data, dir / "raw.csv");
        save_schema(schema, dir / "schema.json");
        const auto loaded_schema = load_schema(dir / "schema.json");
        assert(schema.column_types == loaded_schema.column_types);
        assert(schema.column_order == loaded_schema.column_order);
        assert(schema.feature_names == loaded_schema.feature_names);
        assert(schema.classes == loaded_schema.classes);
        assert(schema.target == loaded_schema.target && schema.task == loaded_schema.task);
        const auto loaded = load_prepared_dataset(dir / "raw.csv", loaded_schema);
        assert_datasets_equal(data, loaded);
        assert((extract_target(loaded, loaded_schema) == std::vector<double>{1, 0, 1}));
        const std::array<std::size_t, 2> order{2, 0};
        const auto subset = loaded.select_rows(order);
        assert((extract_target(subset, loaded_schema) == std::vector<double>{1, 1}));
        assert(std::get<NumericColumn>(subset.get_columns().at("id")).values[0] == 20);
        const std::array<std::size_t, 1> bad{3};
        assert_throws<std::out_of_range>([&] { data.select_rows(bad); });
        Dataset unknown;
        unknown.add_column("target", categories({"new"}));
        assert_throws<std::runtime_error>([&] { extract_target(unknown, schema); });
    }

    void assert_partition(const RowSplit &split, std::size_t n)
    {
        assert(!split.train.empty() && !split.holdout.empty());
        std::vector<int> seen(n, 0);
        for (auto i : split.train) { assert(i < n); ++seen[i]; }
        for (auto i : split.holdout) { assert(i < n); ++seen[i]; }
        assert(std::all_of(seen.begin(), seen.end(), [](int count) { return count == 1; }));
    }

    void test_splits_and_folds()
    {
        const std::vector<double> y{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
        const auto split = train_test_split(y, Task::Classification, 1.0 / 3, 42);
        const auto repeat = train_test_split(y, Task::Classification, 1.0 / 3, 42);
        assert_partition(split, y.size());
        assert(split.train == repeat.train && split.holdout == repeat.holdout);
        assert(split.holdout.size() == 4);
        assert(std::count_if(split.holdout.begin(), split.holdout.end(),
                             [&](auto i) { return y[i] == 0; }) == 2);
        const auto folds = make_folds(y, Task::Classification, 3, 17);
        const auto again = make_folds(y, Task::Classification, 3, 17);
        std::vector<int> validation_count(y.size(), 0);
        for (std::size_t f = 0; f < folds.size(); ++f)
        {
            assert_partition(folds[f], y.size());
            assert(folds[f].train == again[f].train && folds[f].holdout == again[f].holdout);
            assert(folds[f].holdout.size() == 4);
            assert(std::count_if(folds[f].holdout.begin(), folds[f].holdout.end(),
                                 [&](auto i) { return y[i] == 0; }) == 2);
            for (auto i : folds[f].holdout) ++validation_count[i];
        }
        assert(std::all_of(validation_count.begin(), validation_count.end(),
                           [](int count) { return count == 1; }));
        const std::vector<double> numeric{0, 1, 2, 3, 4, 5, 6};
        const auto regression = make_folds(numeric, Task::Regression, 3, 17);
        std::vector<int> coverage(7, 0);
        for (const auto &fold : regression)
        {
            assert_partition(fold, 7);
            assert(fold.holdout.size() == 2 || fold.holdout.size() == 3);
            for (auto i : fold.holdout) ++coverage[i];
        }
        assert(std::all_of(coverage.begin(), coverage.end(), [](int n) { return n == 1; }));
        const auto reg_split = train_test_split(numeric, Task::Regression, 0.3, 5);
        assert_partition(reg_split, 7);
        assert(reg_split.holdout == train_test_split(numeric, Task::Regression, 0.3, 5).holdout);
        assert_throws<std::invalid_argument>([&] { make_folds(y, Task::Classification, 7, 17); });
        assert_throws<std::invalid_argument>([&] { make_folds(y, Task::Classification, 1, 17); });
        assert_throws<std::invalid_argument>([&] { make_folds(y, Task::Regression, 13, 17); });
        assert_throws<std::invalid_argument>([&] { train_test_split(y, Task::Classification, 0.01, 42); });
        assert_throws<std::invalid_argument>([&] { train_test_split(y, Task::Regression, 1.0, 42); });
        const std::vector<double> rare{0, 0, 1};
        assert_throws<std::invalid_argument>([&] { train_test_split(rare, Task::Classification, 0.5, 42); });
    }

    void test_frozen_preprocessing()
    {
        Dataset train;
        train.add_column("id", numbers({1, 2, 3, 4}));
        train.add_column("x", numbers({0, 2, 4, std::nullopt}));
        train.add_column("constant", numbers({7, 7, 7, 7}));
        train.add_column("empty", numbers({std::nullopt, std::nullopt, std::nullopt, std::nullopt}));
        train.add_column("color", categories({"b", "a", std::nullopt, "b"}));
        train.add_column("target", numbers({0, 1, 0, 1}));
        const auto schema = make_schema(train, Task::Classification, "target", {"id"});
        PreprocessingConfig config;
        config.scaling = Scaling::MinMax;
        Preprocessor prep(schema, config);
        assert_throws<std::logic_error>([&] { prep.transform(train); });
        prep.fit(train);
        const auto original = prep.transform(train);
        const std::vector<std::string> names{"x", "constant", "empty", "color___MISSING__", "color_a", "color_b"};
        assert(original.feature_names == names);
        assert(original.matrix.rows() == 4 && original.matrix.cols() == 6);
        // Train min=0, max=4, median=2. Отклик и id исключены.
        assert(almost_equal(original.matrix(1, 0), 0.5));
        assert(almost_equal(original.matrix(3, 0), 0.5));
        assert(original.matrix(2, 3) == 1);
        Dataset holdout;
        holdout.add_column("x", numbers({100, std::nullopt}));
        holdout.add_column("constant", numbers({200, std::nullopt}));
        holdout.add_column("empty", numbers({99, std::nullopt}));
        holdout.add_column("color", categories({"unknown", "a"}));
        // transform не нуждается в target/id и не расширяет словарь.
        const auto transformed = prep.transform(holdout);
        assert(transformed.feature_names == names);
        assert(transformed.matrix.rows() == 2);
        assert(almost_equal(transformed.matrix(0, 0), 25));
        assert(almost_equal(transformed.matrix(1, 0), 0.5));
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j : {1, 2}) assert(transformed.matrix(i, j) == 0);
        for (std::size_t j = 3; j < 6; ++j) assert(transformed.matrix(0, j) == 0);
        assert(transformed.matrix(1, 4) == 1);
        assert_matrices_equal(original.matrix, prep.transform(train).matrix);
        Preprocessor same(schema, config);
        same.fit(train);
        assert_matrices_equal(transformed.matrix, same.transform(holdout).matrix);
        // Второй validation с иным диапазоном не меняет последующие ответы.
        Dataset changed;
        changed.add_column("x", numbers({-10000, 10000}));
        changed.add_column("constant", numbers({-10, 10}));
        changed.add_column("empty", numbers({0, 0}));
        changed.add_column("color", categories({"new", "newer"}));
        prep.transform(changed);
        assert_matrices_equal(transformed.matrix, prep.transform(holdout).matrix);
        assert_matrices_equal(original.matrix, prep.transform(train).matrix);

        Dataset missing_cat;
        missing_cat.add_column("c", categories({std::nullopt, std::nullopt}));
        missing_cat.add_column("y", numbers({0, 1}));
        Preprocessor all_missing(make_schema(missing_cat, Task::Regression, "y"), {});
        all_missing.fit(missing_cat);
        const auto encoded = all_missing.transform(missing_cat);
        assert((encoded.feature_names == std::vector<std::string>{"c___MISSING__"}));
        assert(encoded.matrix(0, 0) == 1 && encoded.matrix(1, 0) == 1);
    }

    void test_metrics()
    {
        const std::vector<double> y{0, 2}, reversed{2, 0}, constant{3, 3}, wrong{3, 4};
        assert(almost_equal(calculate_metric(Metric::MSE, y, reversed), 4));
        assert(almost_equal(calculate_metric(Metric::MAE, y, reversed), 2));
        assert(almost_equal(calculate_metric(Metric::R2, y, reversed), -3));
        assert(calculate_metric(Metric::R2, constant, constant) == 1);
        assert(calculate_metric(Metric::R2, constant, wrong) == 0);
        const std::vector<double> one{0}, empty, bad{std::numeric_limits<double>::infinity(), 0};
        assert_throws<std::invalid_argument>([&] { calculate_metric(Metric::R2, one, one); });
        for (auto metric : {Metric::MSE, Metric::MAE, Metric::R2, Metric::Accuracy,
                            Metric::Precision, Metric::Recall, Metric::F1})
        {
            assert(parse_metric(metric_to_string(metric)) == metric);
            assert_throws<std::invalid_argument>([&] { calculate_metric(metric, empty, empty, 3); });
            assert_throws<std::invalid_argument>([&] { calculate_metric(metric, y, one, 3); });
            assert_throws<std::invalid_argument>([&] { calculate_metric(metric, bad, y, 3); });
            assert_throws<std::invalid_argument>([&] { calculate_metric(metric, y, bad, 3); });
        }
        const std::vector<double> labels{0, 0, 0, 1, 1, 2}, predictions{0, 0, 1, 1, 2, 2};
        // Для классов 0,1,2: P=(1,1/2,1/2), R=(2/3,1/2,1), F1=(4/5,1/2,2/3).
        assert(almost_equal(calculate_metric(Metric::Accuracy, labels, predictions, 3), 2.0 / 3));
        assert(almost_equal(calculate_metric(Metric::Precision, labels, predictions, 3), 2.0 / 3));
        assert(almost_equal(calculate_metric(Metric::Recall, labels, predictions, 3), 13.0 / 18));
        assert(almost_equal(calculate_metric(Metric::F1, labels, predictions, 3), 59.0 / 90));
        const std::vector<double> imbalanced{0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, majority(10, 0);
        assert(almost_equal(calculate_metric(Metric::Accuracy, imbalanced, majority, 2), 0.9));
        assert(almost_equal(calculate_metric(Metric::Precision, imbalanced, majority, 2), 0.45));
        assert(almost_equal(calculate_metric(Metric::Recall, imbalanced, majority, 2), 0.5));
        assert(almost_equal(calculate_metric(Metric::F1, imbalanced, majority, 2), 9.0 / 19));
        // Класс 2 отсутствует и в y, и в прогнозе, но остаётся в macro-среднем.
        assert(almost_equal(calculate_metric(Metric::F1, imbalanced, majority, 3), 6.0 / 19));
        const std::vector<double> invalid_code{-1}, fractional{0.5};
        assert_throws<std::invalid_argument>([&] { calculate_metric(Metric::F1, one, one, 0); });
        assert_throws<std::invalid_argument>([&] { calculate_metric(Metric::Accuracy, invalid_code, one, 2); });
        assert_throws<std::invalid_argument>([&] { calculate_metric(Metric::F1, one, fractional, 2); });
        assert_throws<std::invalid_argument>([&] { calculate_metric(Metric::F1, y, y, 2); });
        assert_throws<std::invalid_argument>([] { validate_metric(Metric::F1, Task::Regression); });
        assert_throws<std::invalid_argument>([] { validate_metric(Metric::MSE, Task::Classification); });
        assert(!is_maximized(Metric::MSE) && !is_maximized(Metric::MAE));
        for (auto m : {Metric::R2, Metric::Accuracy, Metric::Precision, Metric::Recall, Metric::F1})
            assert(is_maximized(m));
    }

    json search_json()
    {
        return json{
            {"task", "regression"}, {"scoring", "mse"},
            {"model", {{"type", "random_forest"}, {"params", {
                {"n_estimators", 2}, {"bootstrap", false}, {"random_state", 123},
                {"n_jobs", 2}, {"max_depth", nullptr}, {"max_features", "all"}}}}},
            {"cv", {{"n_splits", 2}, {"random_state", 17}}},
            {"search", {{"method", "grid"}, {"parameters", {
                {"min_samples_leaf", {{"values", {1, 3}}}},
                {"n_estimators", {{"start", 2}, {"stop", 4}, {"step", 2}}}}}}}};
    }

    void test_ranges_configs_and_factory(const std::filesystem::path &dir)
    {
        const auto integers = make_integer_values(1, 6, 2);
        assert(integers.size() == 3);
        assert(std::get<std::int64_t>(integers[0]) == 1);
        assert(std::get<std::int64_t>(integers[1]) == 3);
        assert(std::get<std::int64_t>(integers[2]) == 5);
        const auto limit = std::numeric_limits<std::int64_t>::max();
        assert(make_integer_values(limit - 1, limit, 2).size() == 1);
        const auto linear = make_real_values(-2, 2, 3, false);
        assert(std::get<double>(linear[0]) == -2 && std::get<double>(linear[1]) == 0 && std::get<double>(linear[2]) == 2);
        const auto log = make_real_values(1, 100, 3, true);
        assert(std::get<double>(log.front()) == 1 && std::get<double>(log.back()) == 100);
        assert(almost_equal(std::get<double>(log[1]), 10));
        assert(make_real_values(2, 2, 3, false).size() == 3);
        assert_throws<std::invalid_argument>([] { make_integer_values(2, 1, 1); });
        assert_throws<std::invalid_argument>([] { make_integer_values(1, 2, 0); });
        assert_throws<std::invalid_argument>([] { make_integer_values(1, 2, -1); });
        assert_throws<std::invalid_argument>([] { make_real_values(2, 1, 2, false); });
        assert_throws<std::invalid_argument>([] { make_real_values(1, 2, 1, false); });
        assert_throws<std::invalid_argument>([] { make_real_values(0, 2, 2, true); });
        assert_throws<std::invalid_argument>([] { make_real_values(-1, 2, 2, true); });
        assert_throws<std::invalid_argument>([] { make_real_values(1, std::numeric_limits<double>::infinity(), 2, false); });
        auto source = search_json();
        write_text(dir / "search.json", source.dump());
        const auto config = load_search_config(dir / "search.json");
        const auto candidates = generate_candidates(config);
        assert(candidates.size() == 4);
        std::set<std::pair<std::size_t, std::size_t>> combinations;
        for (const auto &candidate : candidates)
        {
            const auto &params = std::get<RandomForestParams>(candidate.params);
            combinations.emplace(params.n_estimators, params.min_samples_leaf);
            assert(params.random_state == 123 && params.n_jobs == 2);
            assert(!params.bootstrap && !params.max_depth);
        }
        assert((combinations == std::set<std::pair<std::size_t, std::size_t>>{{2, 1}, {4, 1}, {2, 3}, {4, 3}}));
        // Вещественные множества проверяются отдельно от целочисленных RF-параметров.
        for (const auto &scale : {"linear", "log"})
        {
            auto real_source = source;
            real_source["search"]["parameters"] = {{"n_estimators", {
                {"start", 1.0}, {"stop", 100.0}, {"count", 3}, {"scale", scale}}}};
            write_text(dir / "real.json", real_source.dump());
            const auto real = load_search_config(dir / "real.json");
            assert(real.parameters.at("n_estimators").size() == 3);
            assert(almost_equal(std::get<double>(real.parameters.at("n_estimators")[1]),
                                std::string(scale) == "log" ? 10 : 50.5));
            assert_throws<std::invalid_argument>([&] { generate_candidates(real); });
        }
        for (const json &spec : std::vector<json>{
                 {{"values", json::array()}},
                 {{"values", {1, 2}}, {"start", 1}},
                 {{"start", 1}, {"stop", 2}, {"step", 0}},
                 {{"start", 1}, {"stop", 2}, {"step", 1}, {"count", 2}},
                 {{"start", 1}, {"stop", 2}, {"count", 2}, {"scale", "other"}}})
        {
            auto invalid = source;
            invalid["search"]["parameters"] = {{"n_estimators", spec}};
            write_text(dir / "bad.json", invalid.dump());
            assert_throws<std::invalid_argument>([&] { load_search_config(dir / "bad.json"); });
        }
        auto unknown = config;
        unknown.parameters = {{"unknown", {std::int64_t(1)}}};
        assert_throws<std::invalid_argument>([&] { generate_candidates(unknown); });
        unknown.parameters = {{"n_estimators", {}}};
        assert_throws<std::invalid_argument>([&] { generate_candidates(unknown); });
        assert_throws<std::invalid_argument>([&] { load_model_config(dir / "search.json"); });
        assert_throws<std::runtime_error>([&] { load_search_config(dir / "absent.json"); });

        const auto data = small_regression();
        for (auto task : {Task::Regression, Task::Classification})
        {
            const auto model_config = small_config(task);
            save_model_config(model_config, dir / "model.json");
            const auto restored = load_model_config(dir / "model.json");
            assert(restored.task == task && restored.scoring == model_config.scoring);
            const auto &params = std::get<RandomForestParams>(restored.params);
            assert(params.n_estimators == 2 && params.n_jobs == 2);
            assert(params.random_state == 42 && !params.bootstrap);
            assert(!params.max_depth && !params.max_samples);
            assert(params.max_features.mode == FeatureMode::All);
            const auto schema = make_schema(data, task, "target");
            Preprocessor prep(schema, {});
            prep.fit(data);
            auto model = create_model(restored);
            const auto x = prep.transform(data);
            assert_throws<std::logic_error>([&] { model->predict(x.matrix); });
            const auto target = extract_target(data, schema);
            model->fit(x.matrix, target);
            assert(model->predict(x.matrix) == target);
        }
    }

    void assert_mlp_params_equal(const MLPParams &a, const MLPParams &b)
    {
        assert(a.hidden_layers == b.hidden_layers && a.hidden_width == b.hidden_width);
        assert(a.activation == b.activation && a.epochs == b.epochs);
        assert(almost_equal(a.learning_rate, b.learning_rate));
        assert(almost_equal(a.rho, b.rho) && almost_equal(a.epsilon, b.epsilon));
        assert(a.random_state == b.random_state);
    }

    json mlp_json()
    {
        return json{
            {"task", "regression"}, {"scoring", "mse"},
            {"model", {{"type", "mlp"}, {"params", {
                {"hidden_layers", 1}, {"hidden_width", 4}, {"activation", "sigmoid"},
                {"epochs", 30}, {"learning_rate", 0.003}, {"rho", 0.8},
                {"epsilon", 1e-7}, {"random_state", 19}}}}}};
    }

    void test_mlp_configs_and_factory(const std::filesystem::path &dir)
    {
        const auto source = mlp_json();
        write_text(dir / "mlp.json", source.dump());
        const auto config = load_model_config(dir / "mlp.json");
        assert(config.task == Task::Regression && config.scoring == Metric::MSE);
        const auto &params = std::get<MLPParams>(config.params);
        assert(params.hidden_layers == 1 && params.hidden_width == 4);
        assert(params.activation == Activation::Sigmoid && params.epochs == 30);
        assert(almost_equal(params.learning_rate, 0.003) && almost_equal(params.rho, 0.8));
        assert(params.epsilon == 1e-7 && params.random_state == 19);
        for (auto activation : {Activation::ReLU, Activation::Sigmoid, Activation::Tanh})
        {
            auto changed = config;
            std::get<MLPParams>(changed.params).activation = activation;
            save_model_config(changed, dir / "mlp_roundtrip.json");
            const auto restored = load_model_config(dir / "mlp_roundtrip.json");
            assert(restored.task == changed.task && restored.scoring == changed.scoring);
            assert_mlp_params_equal(std::get<MLPParams>(restored.params), std::get<MLPParams>(changed.params));
            const auto saved = read_json(dir / "mlp_roundtrip.json");
            assert(saved.at("model").at("type") == "mlp");
            assert(saved.at("model").at("params").size() == 8);
        }

        auto defaults = source;
        defaults["model"]["params"] = json::object();
        write_text(dir / "mlp_defaults.json", defaults.dump());
        const auto default_config = load_model_config(dir / "mlp_defaults.json");
        const auto &p = std::get<MLPParams>(default_config.params);
        assert(p.hidden_layers == 2 && p.hidden_width == 32 && p.epochs == 300);
        assert(p.activation == Activation::Tanh && p.random_state == 42);
        assert(p.learning_rate == 0.001 && p.rho == 0.9 && p.epsilon == 1e-8);
        defaults["model"]["params"]["hidden_width"] = 7;
        write_text(dir / "mlp_partial.json", defaults.dump());
        auto expected_defaults = p;
        expected_defaults.hidden_width = 7;
        assert_mlp_params_equal(std::get<MLPParams>(load_model_config(dir / "mlp_partial.json").params), expected_defaults);

        auto classification = source;
        classification["task"] = "classification";
        classification["scoring"] = "f1";
        write_text(dir / "mlp_classification.json", classification.dump());
        assert_throws<std::invalid_argument>([&] { load_model_config(dir / "mlp_classification.json"); });
        auto bad_task = config;
        bad_task.task = Task::Classification;
        bad_task.scoring = Metric::F1;
        assert_throws<std::invalid_argument>([&] { create_model(bad_task); });

        for (const json &bad_params : std::vector<json>{
                 {{"activation", "linear"}}, {{"activation", "unknown"}},
                 {{"hidden_layers", 0}}, {{"hidden_width", -1}}, {{"epochs", 1.5}},
                 {{"random_state", 4294967296ULL}}, {{"n_estimators", 2}}})
        {
            auto bad = source;
            bad["model"]["params"] = bad_params;
            write_text(dir / "mlp_bad.json", bad.dump());
            assert_throws<std::invalid_argument>([&] { load_model_config(dir / "mlp_bad.json"); });
        }

        const auto data = small_regression();
        const auto schema = make_schema(data, Task::Regression, "target");
        Preprocessor prep(schema, {});
        prep.fit(data);
        const auto x = prep.transform(data);
        const auto y = extract_target(data, schema);
        auto model = create_model(config);
        assert(model);
        assert_throws<std::logic_error>([&] { model->predict(x.matrix); });
        model->fit(x.matrix, y);
        MLPRegressor direct(params);
        direct.fit(x.matrix, y);
        // Поведение фабрики проверяется через IModel, без определения динамического типа.
        assert(model->predict(x.matrix) == direct.predict(x.matrix));
    }

    void test_mlp_grid_cv_and_csv(const std::filesystem::path &dir)
    {
        auto source = mlp_json();
        source["cv"] = {{"n_splits", 2}, {"random_state", 17}};
        source["search"] = {{"method", "grid"}, {"parameters", {
            {"hidden_width", {{"start", 2}, {"stop", 4}, {"step", 2}}},
            {"learning_rate", {{"start", 0.001}, {"stop", 0.003}, {"count", 2}, {"scale", "linear"}}}}}};
        write_text(dir / "mlp_search.json", source.dump());
        const auto search = load_search_config(dir / "mlp_search.json");
        assert(search.n_splits == 2 && search.random_state == 17);
        const auto candidates = generate_candidates(search);
        assert(candidates.size() == 4);
        std::set<std::pair<std::size_t, double>> combinations;
        for (const auto &candidate : candidates)
        {
            const auto &p = std::get<MLPParams>(candidate.params);
            combinations.emplace(p.hidden_width, p.learning_rate);
            auto expected = std::get<MLPParams>(search.model.params);
            expected.hidden_width = p.hidden_width;
            expected.learning_rate = p.learning_rate;
            assert_mlp_params_equal(p, expected);
            assert(candidate.task == Task::Regression && candidate.scoring == Metric::MSE);
        }
        assert((combinations == std::set<std::pair<std::size_t, double>>{
            {2, 0.001}, {2, 0.003}, {4, 0.001}, {4, 0.003}}));
        for (const auto &name : {"hidden_width", "epochs", "unknown", "activation"})
        {
            auto bad = search;
            bad.parameters = {{name, {std::int64_t(0)}}};
            if (std::string(name) == "activation") bad.parameters = {{name, {std::string("linear")}}};
            assert_throws<std::invalid_argument>([&] { generate_candidates(bad); });
        }
        const auto data = small_regression();
        const auto schema = make_schema(data, Task::Regression, "target");
        const auto y = extract_target(data, schema);
        const auto folds = make_folds(y, Task::Regression, search.n_splits, search.random_state);
        auto invalid_search = search;
        invalid_search.parameters = {{"learning_rate", {0.0}}};
        const auto invalid = generate_candidates(invalid_search).front();
        const auto results = run_grid_search(data, schema, {}, {invalid, candidates.front()}, folds);
        assert(results.size() == 2 && select_best_candidate(results) == 1);
        assert(!results[0].mean && !results[0].stddev && results[0].fold_scores.empty());
        assert(!results[0].invalid_reason.empty());
        const auto &valid = results[1];
        assert(valid.mean && valid.stddev && valid.invalid_reason.empty());
        assert(valid.fold_scores.size() == folds.size());
        for (std::size_t i = 0; i < folds.size(); ++i)
        {
            const auto train = data.select_rows(folds[i].train);
            const auto holdout = data.select_rows(folds[i].holdout);
            const auto fitted = train_model(train, schema, {}, candidates.front());
            const auto predictions = predict_model(fitted, holdout);
            const double expected = calculate_metric(Metric::MSE, extract_target(holdout, schema), predictions);
            assert(almost_equal(valid.fold_scores[i], expected));
        }
        const double a = valid.fold_scores[0], b = valid.fold_scores[1];
        assert(almost_equal(*valid.mean, (a + b) / 2));
        assert(almost_equal(*valid.stddev, std::abs(a - b) / 2));
        const auto repeat = cross_validate(data, schema, {}, candidates.front(), folds);
        assert(repeat.fold_scores == valid.fold_scores);
        for (const auto &bad_params : std::vector<MLPParams>{
                 [] { MLPParams p; p.hidden_width = 0; return p; }(),
                 [] { MLPParams p; p.hidden_layers = 0; return p; }(),
                 [] { MLPParams p; p.epochs = 0; return p; }(),
                 [] { MLPParams p; p.rho = 1; return p; }(),
                 [] { MLPParams p; p.epsilon = 0; return p; }(),
                 [] { MLPParams p; p.activation = Activation::Linear; return p; }(),
                 [] { MLPParams p; p.learning_rate = std::numeric_limits<double>::quiet_NaN(); return p; }()})
        {
            auto bad = search.model;
            bad.params = bad_params;
            const auto rejected = cross_validate(data, schema, {}, bad, folds);
            assert(!rejected.mean && !rejected.stddev && rejected.fold_scores.empty());
            assert(!rejected.invalid_reason.empty());
        }
        save_search_results(results, folds.size(), dir / "mlp_cv.csv");
        const auto table = load_dataset(dir / "mlp_cv.csv");
        assert(table.get_num_rows() == 2);
        assert((table.get_feature_names() == std::vector<std::string>{
            "candidate_id", "task", "scoring", "hidden_layers", "hidden_width", "activation",
            "epochs", "learning_rate", "rho", "epsilon", "random_state", "fold_1", "fold_2",
            "mean", "stddev", "valid", "invalid_reason"}));
        const auto &p = std::get<MLPParams>(valid.config.params);
        assert(number_at(table, "candidate_id", 1) == 1);
        assert(category_at(table, "task", 1) == "regression" && category_at(table, "scoring", 1) == "mse");
        assert(number_at(table, "hidden_layers", 1) == p.hidden_layers);
        assert(number_at(table, "hidden_width", 1) == p.hidden_width);
        assert(category_at(table, "activation", 1) == "sigmoid");
        assert(number_at(table, "epochs", 1) == p.epochs);
        assert(almost_equal(number_at(table, "learning_rate", 1), p.learning_rate));
        assert(almost_equal(number_at(table, "rho", 1), p.rho));
        assert(number_at(table, "epsilon", 1) == p.epsilon);
        assert(number_at(table, "random_state", 1) == p.random_state);
        assert(almost_equal(number_at(table, "fold_1", 1), a));
        assert(almost_equal(number_at(table, "fold_2", 1), b));
        assert(almost_equal(number_at(table, "mean", 1), *valid.mean));
        assert(almost_equal(number_at(table, "stddev", 1), *valid.stddev));
        assert(category_at(table, "valid", 0) == "false" && category_at(table, "valid", 1) == "true");
        assert(category_at(table, "invalid_reason", 0) == results[0].invalid_reason);
        for (const auto &name : {"mean", "stddev", "fold_1", "fold_2"})
            assert(!std::get<NumericColumn>(table.get_columns().at(name)).values.at(0));
    }

    void test_mlp_grid_search_divergence()
    {
        Dataset data;
        data.add_column("x", numbers({0, 0, 0, 0}));
        data.add_column("target", numbers({2, 2, 2, 2}));
        const auto schema = make_schema(data, Task::Regression, "target");
        const std::vector<RowSplit> folds{{{0, 1}, {2, 3}}, {{2, 3}, {0, 1}}};
        MLPParams params;
        params.hidden_layers = 1;
        params.hidden_width = 1;
        params.activation = Activation::ReLU;
        params.epochs = 2;
        params.random_state = 42;
        params.learning_rate = std::numeric_limits<double>::max();
        ModelConfig divergent;
        divergent.task = Task::Regression;
        divergent.scoring = Metric::MSE;
        divergent.params = params;
        auto successful = divergent;
        std::get<MLPParams>(successful.params).learning_rate = 0.001;

        // После преобразования нулевые признаки остаются нулевыми. При ReLU
        // скрытые градиенты равны нулю, а выходное смещение имеет градиент -4.
        // Чрезмерный шаг вызывает переполнение независимо от seed и порядка строк.
        std::string reason;
        try { train_model(data.select_rows(folds[0].train), schema, {}, divergent); }
        catch (const NumericalDivergence &e) { reason = e.what(); }
        assert(!reason.empty());
        assert(reason.find("параметра") != std::string::npos);

        const auto results = run_grid_search(data, schema, {}, {divergent, successful}, folds);
        assert(results.size() == 2);
        const auto &rejected = results[0];
        assert(!rejected.mean && !rejected.stddev && rejected.fold_scores.empty());
        assert(rejected.invalid_reason.find("Fold 1:") != std::string::npos);
        assert(rejected.invalid_reason.find("Численная расходимость") != std::string::npos);
        assert(rejected.invalid_reason.find(reason) != std::string::npos);
        const auto &valid = results[1];
        assert(valid.invalid_reason.empty());
        assert(valid.mean && std::isfinite(*valid.mean));
        assert(valid.stddev && std::isfinite(*valid.stddev));
        assert(valid.fold_scores.size() == folds.size());
        for (double score : valid.fold_scores) assert(std::isfinite(score));
        const auto direct = cross_validate(data, schema, {}, successful, folds);
        assert(valid.fold_scores == direct.fold_scores && valid.mean == direct.mean);
        assert(select_best_candidate(results) == 1);
        assert_throws<std::runtime_error>([&] { select_best_candidate({rejected}); });
    }

    void test_selection_and_cv(const std::filesystem::path &dir)
    {
        for (auto metric : {Metric::MSE, Metric::F1})
        {
            CVResult a, b, invalid;
            a.config.scoring = b.config.scoring = invalid.config.scoring = metric;
            a.mean = 2; b.mean = 1;
            assert(select_best_candidate({invalid, a, b}) == (metric == Metric::MSE ? 2 : 1));
            b.mean = 2;
            assert(select_best_candidate({invalid, a, b}) == 1);
            assert_throws<std::runtime_error>([&] { select_best_candidate({invalid}); });
        }
        const auto data = small_regression();
        const auto schema = make_schema(data, Task::Regression, "target");
        auto config = small_config();
        std::get<RandomForestParams>(config.params).min_samples_leaf = 10; // Средние листьев: 1.5 и 6.
        const std::vector<RowSplit> folds{{{0, 1, 2, 3}, {4, 5}}, {{4, 5}, {0, 1, 2, 3}}};
        const auto result = cross_validate(data, schema, {}, config, folds);
        assert(result.fold_scores == std::vector<double>({20.25, 27}));
        assert(result.mean == 23.625 && result.stddev == 3.375 && result.invalid_reason.empty());
        auto incompatible = config;
        std::get<RandomForestParams>(incompatible.params).bootstrap = true;
        std::get<RandomForestParams>(incompatible.params).max_samples = 3; // Допустим в первом фолде, но не во втором.
        const auto partial = cross_validate(data, schema, {}, incompatible, folds);
        assert(partial.fold_scores.size() == 1 && !partial.mean && !partial.stddev);
        assert(!partial.invalid_reason.empty());
        auto results = run_grid_search(data, schema, {}, {incompatible, config}, folds);
        assert(select_best_candidate(results) == 1);
        save_search_results(results, 2, dir / "cv.csv");
        save_model_config(results[1].config, dir / "best.json");
        assert(std::get<RandomForestParams>(load_model_config(dir / "best.json").params).min_samples_leaf == 10);
        incompatible = config;
        std::get<RandomForestParams>(incompatible.params).max_features = {FeatureMode::Count, 2};
        const auto no_features = cross_validate(data, schema, {}, incompatible, folds);
        assert(!no_features.mean && !no_features.invalid_reason.empty());
        assert_throws<std::runtime_error>([&] { select_best_candidate({no_features, partial}); });
        assert_throws<std::invalid_argument>([&] { run_grid_search(data, schema, {}, {}, folds); });
        auto r2 = config;
        r2.scoring = Metric::R2;
        const std::vector<RowSplit> too_small{{{0, 1, 2, 3, 4}, {5}}, {{5}, {0, 1, 2, 3, 4}}};
        assert_throws<std::invalid_argument>([&] { cross_validate(data, schema, {}, r2, too_small); });

        // Общие фолды передаются в поиск явно; результаты сверяются с отдельными вызовами.
        const auto y = extract_target(data, schema);
        const auto shared = make_folds(y, Task::Regression, 2, 17);
        auto deep = small_config();
        std::get<RandomForestParams>(deep.params).bootstrap = true;
        auto shallow = deep;
        std::get<RandomForestParams>(shallow.params).max_depth = 2;
        const auto both = run_grid_search(data, schema, {}, {deep, shallow}, shared);
        const auto repeat = run_grid_search(data, schema, {}, {deep, shallow}, shared);
        for (std::size_t i = 0; i < 2; ++i)
        {
            const auto direct = cross_validate(data, schema, {}, i == 0 ? deep : shallow, shared);
            assert(both[i].fold_scores == direct.fold_scores);
            assert(both[i].fold_scores == repeat[i].fold_scores);
            assert(both[i].mean == repeat[i].mean && both[i].stddev == repeat[i].stddev);
        }
        const auto unchanged = make_folds(y, Task::Regression, 2, 17);
        for (std::size_t f = 0; f < shared.size(); ++f)
            assert(shared[f].train == unchanged[f].train && shared[f].holdout == unchanged[f].holdout);
    }

    void test_final_training_and_predictions(const std::filesystem::path &dir)
    {
        const auto train = small_regression();
        for (auto task : {Task::Regression, Task::Classification})
        {
            const auto schema = make_schema(train, task, "target");
            auto config = small_config(task);
            Dataset test;
            test.add_column("x", numbers({1, 4}));
            test.add_column("target", task == Task::Regression ? numbers({1, 5}) : numbers({0, 6}));
            const auto trained = train_model(train, schema, {}, config);
            const auto result = evaluate_model(trained, train, test, schema);
            const std::vector<double> expected = task == Task::Regression
                ? std::vector<double>{0, 6} : std::vector<double>{0, 1};
            assert(result.test_predictions == expected);
            assert(result.test_targets == extract_target(test, schema));
            assert(result.metrics.size() == (task == Task::Regression ? 3 : 4));
            for (const auto &row : result.metrics)
            {
                if (task == Task::Regression)
                {
                    // Test: истинные {1,5}, прогноз {0,6}; ошибки -1 и +1.
                    assert(almost_equal(row.train_score, row.metric == Metric::R2 ? 1 : 0));
                    assert(almost_equal(row.test_score, row.metric == Metric::R2 ? 0.75 : 1));
                }
                else
                {
                    assert(row.train_score == 1 && row.test_score == 1);
                }
            }
            save_metrics(result, dir / "metrics.csv");
            save_predictions(result, dir / "predictions.csv");
            const auto metrics = load_dataset(dir / "metrics.csv");
            const auto predictions = load_dataset(dir / "predictions.csv");
            assert(metrics.get_num_rows() == result.metrics.size());
            for (std::size_t i = 0; i < result.metrics.size(); ++i)
            {
                assert(category_at(metrics, "metric", i) == metric_to_string(result.metrics[i].metric));
                assert(number_at(metrics, "train", i) == result.metrics[i].train_score);
                assert(number_at(metrics, "test", i) == result.metrics[i].test_score);
            }
            assert(predictions.get_num_rows() == 2);
            for (std::size_t i = 0; i < 2; ++i)
            {
                assert(number_at(predictions, "row_index", i) == i);
                assert(number_at(predictions, "y_true", i) == result.test_targets[i]);
                assert(number_at(predictions, "y_pred", i) == expected[i]);
            }

            std::get<RandomForestParams>(config.params).bootstrap = true;
            const auto parallel = train_model(train, schema, {}, config);
            const auto repeat = train_model(train, schema, {}, config);
            assert(predict_model(parallel, test) == predict_model(repeat, test));
            std::get<RandomForestParams>(config.params).n_jobs = 1;
            const auto serial = train_model(train, schema, {}, config);
            assert(predict_model(parallel, test) == predict_model(serial, test));
        }
    }

    // Тестовая модель наблюдает вызовы; предметных алгоритмов обучения в ней нет.
    class ObservingModel : public IModel
    {
    public:
        bool good_baseline = true;
        mutable std::vector<Matrix> inputs;
        std::size_t fits = 0;

        void fit(const Matrix &, std::span<const double>) override
        {
            ++fits;
            assert(false && "permutation_importance must not fit the model");
        }

        std::vector<double> predict(const Matrix &x) const override
        {
            inputs.push_back(x);
            // Истинный y равен нулю. baseline и перестановки имеют заранее
            // заданное качество, независимо от случайного совпадения перестановок.
            const bool correct = inputs.size() == 1 ? good_baseline : !good_baseline;
            return std::vector<double>(x.rows(), correct ? 0.0 : 1.0);
        }
    };

    void test_importance_trace(Task task, bool good_baseline)
    {
        Dataset train;
        train.add_column("x", numbers({1, 2, 3, 4}));
        train.add_column("z", numbers({10, 20, std::nullopt, 40}));
        train.add_column("color", categories({"b", "a", std::nullopt, "b"}));
        train.add_column("id", numbers({101, 102, 103, 104}));
        train.add_column("target", numbers({0, 1, 0, 1}));
        const auto schema = make_schema(train, task, "target", {"id"});
        Preprocessor prep(schema, {});
        prep.fit(train);
        Dataset test;
        test.add_column("x", numbers({1, 2, 3, 4}));
        test.add_column("z", numbers({10, 20, std::nullopt, 40}));
        test.add_column("color", categories({"b", "a", "unknown", std::nullopt}));
        test.add_column("id", numbers({101, 102, 103, 104}));
        test.add_column("target", numbers({0, 0, 0, 0}));
        const auto untouched = test;
        const auto original = prep.transform(test);
        assert((original.feature_names == std::vector<std::string>{
            "x", "z", "color___MISSING__", "color_a", "color_b"}));
        const auto train_before = prep.transform(train);
        auto observer = std::make_unique<ObservingModel>();
        auto *view = observer.get();
        view->good_baseline = good_baseline;
        TrainedModel trained{std::move(prep), std::move(observer)};
        const auto metric = task == Task::Regression ? Metric::MSE : Metric::Accuracy;
        constexpr std::size_t repeats = 5;
        const auto result = permutation_importance(trained, test, schema, metric, repeats, 123);
        // Ровно один исходный baseline и по одному predict на признак × повтор.
        assert(view->inputs.size() == 1 + 3 * repeats && view->fits == 0);
        assert_matrices_equal(view->inputs[0], original.matrix);
#ifdef __GLIBCXX__
        // Независимая фикстура std::shuffle индексов {0,1,2,3}, mt19937(123),
        // GCC/libstdc++. Каждый вызов shuffle начинался с исходного массива.
        // Различает восстановление test, накопление перестановок и сброс RNG.
        const std::array<std::array<int, 4>, 5> expected_x{{
            {{4, 2, 3, 1}}, {{2, 4, 1, 3}}, {{4, 1, 3, 2}},
            {{4, 2, 3, 1}}, {{1, 4, 2, 3}}}};
        for (std::size_t r = 0; r < repeats; ++r)
            for (std::size_t row = 0; row < 4; ++row)
                assert(view->inputs[r + 1](row, 0) == expected_x[r][row]);
#endif
        assert(result.size() == 3);
        for (std::size_t j = 0; j < result.size(); ++j)
        {
            assert(result[j].feature_name == schema.feature_names[j]);
            assert(almost_equal(result[j].mean, good_baseline ? 1 : -1));
            assert(result[j].stddev == 0);
            // Блоки соответствуют исходным признакам; one-hot не перемешивается отдельно.
            const std::size_t first = j < 2 ? j : 2;
            const std::size_t last = j < 2 ? j + 1 : 5;
            std::vector<std::vector<double>> original_rows;
            for (std::size_t row = 0; row < 4; ++row)
            {
                std::vector<double> block;
                for (auto c = first; c < last; ++c) block.push_back(original.matrix(row, c));
                original_rows.push_back(block);
            }
            std::sort(original_rows.begin(), original_rows.end());
            for (std::size_t r = 0; r < repeats; ++r)
            {
                const auto &seen = view->inputs[1 + j * repeats + r];
                assert(seen.rows() == 4 && seen.cols() == 5);
                std::vector<std::vector<double>> rows;
                for (std::size_t row = 0; row < 4; ++row)
                {
                    std::vector<double> block;
                    for (std::size_t c = 0; c < 5; ++c)
                    {
                        if (c >= first && c < last) block.push_back(seen(row, c));
                        else assert(seen(row, c) == original.matrix(row, c));
                    }
                    rows.push_back(block);
                }
                std::sort(rows.begin(), rows.end());
                assert(rows == original_rows);
            }
        }
        assert_datasets_equal(test, untouched); // Включая y, id и реальные пропуски.
        assert_matrices_equal(original.matrix, trained.preprocessor.transform(test).matrix);
        assert_matrices_equal(train_before.matrix, trained.preprocessor.transform(train).matrix);
        // Тот же seed воспроизводит не только итог, но и все входы predict.
        const auto trace = view->inputs;
        view->inputs.clear();
        const auto again = permutation_importance(trained, test, schema, metric, repeats, 123);
        assert(again.size() == result.size());
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            assert(again[i].feature_name == result[i].feature_name);
            assert(again[i].mean == result[i].mean && again[i].stddev == result[i].stddev);
        }
        assert(view->inputs.size() == trace.size());
        for (std::size_t i = 0; i < trace.size(); ++i)
            assert_matrices_equal(view->inputs[i], trace[i]);
        assert_throws<std::invalid_argument>([&] {
            permutation_importance(trained, test, schema, metric, 0, 123);
        });
    }

    class ProjectionModel : public IModel
    {
    public:
        mutable std::vector<Matrix> inputs;
        void fit(const Matrix &, std::span<const double>) override { assert(false); }
        std::vector<double> predict(const Matrix &x) const override
        {
            inputs.push_back(x);
            std::vector<double> result(x.rows());
            for (std::size_t i = 0; i < x.rows(); ++i) result[i] = x(i, 0);
            return result;
        }
    };

    void test_real_signal_and_population_std(const std::filesystem::path &dir)
    {
        Dataset data;
        data.add_column("x", numbers({0, 1}));
        data.add_column("constant", numbers({7, 7}));
        data.add_column("target", numbers({0, 1}));
        const auto schema = make_schema(data, Task::Regression, "target");
        Preprocessor prep(schema, {});
        prep.fit(data);
        auto model = std::make_unique<ProjectionModel>();
        const auto *view = model.get();
        TrainedModel trained{std::move(prep), std::move(model)};
        const auto result = permutation_importance(trained, data, schema, Metric::MSE, 4, 123);
        assert(result.size() == 2 && result[0].feature_name == "x" && result[1].feature_name == "constant");
        // Для двух строк только два ответа: MSE=0 (исходный) или MSE=1 (обмен).
        // Проверяем моменты по числу наблюдённых обменов, без повторения формул метрики.
        std::size_t swapped = 0;
        for (std::size_t r = 1; r <= 4; ++r)
            if (view->inputs[r](0, 0) == 1) ++swapped;
        assert(swapped > 0 && swapped < 4);
        const double fraction = swapped / 4.0;
        assert(almost_equal(result[0].mean, fraction));
        assert(almost_equal(result[0].stddev, std::sqrt(fraction * (1 - fraction))));
        assert(result[1].mean == 0 && result[1].stddev == 0);
        save_feature_importance(result, dir / "importance.csv");
    }

    // Дополнительная проверка сохранённых экспериментов. Обычные модульные
    // тесты выше используют собственные маленькие данные и не требуют data/.
    // CSV/JSON читаются существующими функциями ядра, модели не переобучаются.
    void assert_saved_parameter(const Dataset &table, const std::string &name,
                                std::size_t row, const json &expected)
    {
        if (expected.is_number())
            assert(almost_equal(number_at(table, name, row), expected.get<double>()));
        else
            assert(category_at(table, name, row) ==
                   (expected.is_string() ? expected.get<std::string>() : expected.dump()));
    }

    std::map<std::string, std::string> snapshot_artifacts(const std::filesystem::path &root)
    {
        std::map<std::string, std::string> result;
        for (const auto &name : {"data", "configs", "results"})
            for (const auto &entry : std::filesystem::recursive_directory_iterator(root / name))
                if (entry.is_regular_file())
                {
                    std::ifstream file(entry.path(), std::ios::binary);
                    assert(file.is_open());
                    result.emplace(entry.path().lexically_relative(root).generic_string(),
                                   std::string(std::istreambuf_iterator<char>(file), {}));
                }
        return result;
    }

    void test_saved_experiment(const std::filesystem::path &root,
                               const std::filesystem::path &dir, bool regression)
    {
        const auto data_dir = root / (regression ? "data/regression_smoke" : "data");
        const auto results_dir = root / (regression ? "results/regression_smoke" : "results");
        const auto schema = load_schema(data_dir / "schema.json");
        const auto stats = read_json(results_dir / "dataset_stats.json");
        const auto source = load_dataset(data_dir / (regression ? "source.csv" : "data.csv"),
                                         ',', "NA", schema.column_types);
        const auto train = load_prepared_dataset(data_dir / "train.csv", schema);
        const auto test = load_prepared_dataset(data_dir / "test.csv", schema);
        assert(source.get_num_rows() == (regression ? 24 : 615));
        assert(train.get_num_rows() == (regression ? 18 : 492));
        assert(test.get_num_rows() == (regression ? 6 : 123));
        const RowSplit split{stats.at("split").at("train_indices").get<std::vector<std::size_t>>(),
                             stats.at("split").at("test_indices").get<std::vector<std::size_t>>()};
        assert_partition(split, source.get_num_rows());
        assert_datasets_equal(train, source.select_rows(split.train));
        assert_datasets_equal(test, source.select_rows(split.holdout));
        // Проверяется согласованность сохранённой статистики с исходными
        // данными и порядком частей; ручные примеры статистик находятся ниже.
        save_dataset_stats(source, train, test, schema, split,
                           stats.at("split").at("test_size").get<double>(),
                           stats.at("split").at("random_state").get<std::uint32_t>(),
                           dir / "checked_stats.json");
        assert(read_json(dir / "checked_stats.json") == stats);
        if (regression)
            for (std::size_t i = 0; i < 24; ++i)
            {
                assert(number_at(source, "x1", i) == i);
                assert(number_at(source, "x2", i) == (i * 7) % 11);
                assert(category_at(source, "group", i) == (i % 2 == 0 ? "A" : "B"));
                assert(number_at(source, "target", i) == 3 * i + 2 * ((i * 7) % 11) + (i % 2 == 0 ? 5 : 0));
            }

        for (const std::string family : {"deep", "shallow"})
        {
            const std::string prefix = family + (regression ? "" : "_forest");
            const auto config_path = regression ? root / "configs/regression_smoke" / (family + ".json")
                                                : root / "configs" / ("search_" + prefix + ".json");
            const auto config = load_search_config(config_path);
            const auto candidates = generate_candidates(config);
            const auto table = load_dataset(results_dir / (prefix + "_search.csv"));
            assert(table.get_num_rows() == candidates.size());
            assert(read_json(results_dir / ("best_" + prefix + "_search.json")) == read_json(config_path));
            assert(read_json(results_dir / ("best_" + prefix + "_preprocessing.json")) ==
                   read_json(root / "configs/preprocessing.json"));
            std::vector<CVResult> results;
            for (std::size_t i = 0; i < candidates.size(); ++i)
            {
                assert(number_at(table, "candidate_id", i) == i);
                assert(category_at(table, "task", i) == task_to_string(schema.task));
                assert(category_at(table, "scoring", i) == metric_to_string(config.model.scoring));
                assert(category_at(table, "valid", i) == "true");
                const auto &reason = table.get_columns().at("invalid_reason");
                assert(std::visit([i](const auto &column) { return !column.values.at(i).has_value(); }, reason));
                save_model_config(candidates[i], dir / "candidate.json");
                const auto concrete = read_json(dir / "candidate.json");
                for (const auto &[name, value] : concrete.at("model").at("params").items())
                    assert_saved_parameter(table, name, i, value);
                CVResult row;
                row.config = candidates[i];
                double sum = 0, sum_of_squares = 0;
                for (std::size_t f = 0; f < config.n_splits; ++f)
                {
                    const double score = number_at(table, "fold_" + std::to_string(f + 1), i);
                    row.fold_scores.push_back(score);
                    sum += score;
                    sum_of_squares += score * score;
                }
                row.mean = number_at(table, "mean", i);
                row.stddev = number_at(table, "stddev", i);
                // Эквивалентная проверка моментов E[x] и E[x²], без копии CV.
                assert(almost_equal(*row.mean, sum / config.n_splits));
                assert(almost_equal(*row.stddev * *row.stddev + *row.mean * *row.mean,
                                    sum_of_squares / config.n_splits));
                results.push_back(row);
            }
            const auto best = select_best_candidate(results);
            assert(best == (regression ? (family == "deep" ? 0 : 2) : (family == "deep" ? 1 : 4)));
            save_model_config(candidates[best], dir / "best.json");
            assert(read_json(dir / "best.json") == read_json(results_dir / ("best_" + prefix + ".json")));
            const auto concrete = load_model_config(results_dir / ("best_" + prefix + ".json"));
            assert(concrete.task == schema.task && concrete.scoring == config.model.scoring);

            const auto predictions = load_dataset(results_dir / (prefix + "_predictions.csv"));
            const auto target = extract_target(test, schema);
            assert(predictions.get_num_rows() == target.size());
            std::vector<double> predicted;
            for (std::size_t i = 0; i < target.size(); ++i)
            {
                assert(number_at(predictions, "row_index", i) == i);
                assert(number_at(predictions, "y_true", i) == target[i]);
                predicted.push_back(number_at(predictions, "y_pred", i));
            }
            const auto metrics = load_dataset(results_dir / (prefix + "_metrics.csv"));
            const auto expected_metrics = metrics_for_task(schema.task);
            assert(metrics.get_num_rows() == expected_metrics.size());
            std::set<Metric> metric_names;
            for (std::size_t i = 0; i < metrics.get_num_rows(); ++i)
            {
                const auto metric = parse_metric(category_at(metrics, "metric", i));
                assert(metric_names.insert(metric).second);
                assert(almost_equal(number_at(metrics, "test", i),
                                    calculate_metric(metric, target, predicted, schema.classes.size())));
                assert(std::isfinite(number_at(metrics, "train", i)));
            }
            assert(metric_names == std::set<Metric>(expected_metrics.begin(), expected_metrics.end()));

            const auto importance = load_dataset(results_dir / (prefix + "_importance.csv"));
            assert(importance.get_num_rows() == schema.feature_names.size());
            std::set<std::string> features;
            double previous = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < importance.get_num_rows(); ++i)
            {
                assert(features.insert(category_at(importance, "feature", i)).second);
                const double mean = number_at(importance, "mean_importance", i);
                assert(mean <= previous && number_at(importance, "stddev", i) >= 0);
                previous = mean;
            }
            assert(features == std::set<std::string>(schema.feature_names.begin(), schema.feature_names.end()));
        }
    }

    void test_saved_statistics(const std::filesystem::path &dir)
    {
        Dataset data;
        data.add_column("x", numbers({1, 3, std::nullopt, 5}));
        data.add_column("color", categories({"a", "b", std::nullopt, "a"}));
        data.add_column("target", categories({"yes", "no", "yes", "no"}));
        const auto schema = make_schema(data, Task::Classification, "target");
        const RowSplit split{{0, 1}, {2, 3}};
        save_dataset_stats(data, data.select_rows(split.train), data.select_rows(split.holdout),
                           schema, split, 0.5, 42, dir / "stats.json");
        const auto stats = read_json(dir / "stats.json");
        assert(stats.at("split").at("train_indices") == split.train);
        assert(stats.at("split").at("test_indices") == split.holdout);
        const auto &x = stats.at("all").at("features").at("x");
        assert(x.at("missing_count") == 1 && x.at("min") == 1 && x.at("max") == 5);
        assert(x.at("mean") == 3 && x.at("median") == 3);
        assert(almost_equal(x.at("variance").get<double>(), 8.0 / 3));
        const auto &color = stats.at("all").at("features").at("color");
        assert(color.at("missing_count") == 1);
        assert((color.at("frequencies") == json{{"a", 2}, {"b", 1}}));
        assert(stats.at("all").at("total_feature_missing") == 2);
        assert(stats.at("train").at("features").at("x").at("mean") == 2);
        assert(stats.at("test").at("features").at("x").at("mean") == 5);
        const auto &classes = stats.at("all").at("target").at("class_distribution");
        assert(classes.size() == 2 && classes[0].at("label") == "no" && classes[1].at("label") == "yes");
        for (const auto &row : classes)
            assert(row.at("count") == 2 && row.at("fraction") == 0.5);
    }
}

int main(int argc, char **argv)
{
    if (argc == 3 && std::string(argv[1]) == "--artifacts")
    {
        const auto root = std::filesystem::canonical(argv[2]);
        const auto before = snapshot_artifacts(root);
        const auto dir = output_directory("artifacts");
        test_saved_experiment(root, dir, false);
        test_saved_experiment(root, dir, true);
        assert(before == snapshot_artifacts(root));
        std::cout << "Lab 5 saved artifacts passed; " << before.size() << " files unchanged\n";
        return 0;
    }
    if (argc != 1)
    {
        std::cerr << "Usage: test_lab5 [--artifacts <repository-root>]\n";
        return 2;
    }
    const auto dir = output_directory("tests");

    // prepare_data: исходные данные, схема, разбиения и предобработка.
    test_raw_roundtrip(dir);
    test_saved_statistics(dir);
    test_splits_and_folds();
    test_frozen_preprocessing();

    // tune_model: метрики, конфигурации, фабрика и CV/поиск.
    test_metrics();
    test_ranges_configs_and_factory(dir);
    test_selection_and_cv(dir);
    test_mlp_configs_and_factory(dir);
    test_mlp_grid_cv_and_csv(dir);
    test_mlp_grid_search_divergence();

    // evaluate_model: обученные объекты, перестановки и воспроизводимость.
    test_final_training_and_predictions(dir);
    for (auto task : {Task::Regression, Task::Classification})
        for (bool good : {true, false}) test_importance_trace(task, good);
    test_real_signal_and_population_std(dir);
    std::cout << "Lab 5 tests passed\n";
}
