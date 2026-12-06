#pragma once

#include "imodel.hpp"
#include "model_config.hpp"

#include <memory>

std::unique_ptr<IModel> create_model(
    const ModelConfig &config);