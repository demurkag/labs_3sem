#pragma once

#include "dataset_schema.hpp"
#include "enums.hpp"

#include <filesystem>
#include <string>
#include <vector>

struct PreprocessingConfig
{
    NumericImputation imputation = NumericImputation::Median;
    Scaling scaling = Scaling::None;
    Encoding encoding = Encoding::OneHot;
};

class Preprocessor
{
private:
    DatasetSchema schema_;
    PreprocessingConfig config_;

    DatasetInfo info_;

    std::vector<std::string> feature_names_;

    bool fitted_ = false;

    Dataset select_features(const Dataset &dataset) const;

public:
    Preprocessor(
        const DatasetSchema &schema,
        const PreprocessingConfig &config);

    void fit(const Dataset &train);

    TransformedDataset transform(const Dataset &dataset) const;
};

PreprocessingConfig load_preprocessing_config(
    const std::filesystem::path &filepath);