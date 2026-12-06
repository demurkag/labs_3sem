#pragma once

#include "dataset.hpp"
#include "data_split.hpp"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct DatasetSchema
{
    Task task = Task::Classification;

    std::string target;

    std::unordered_map<std::string, ColumnType> column_types;

    std::vector<std::string> column_order;

    std::vector<std::string> feature_names;

    std::vector<std::string> classes;
};

Task parse_task(const std::string &name);

std::string task_to_string(Task task);

DatasetSchema make_schema(
    const Dataset &dataset,
    Task task,
    const std::string &target,
    const std::unordered_set<std::string> &excluded_columns = {});

void save_schema(
    const DatasetSchema &schema,
    const std::filesystem::path &filepath);

DatasetSchema load_schema(
    const std::filesystem::path &filepath);

Dataset load_prepared_dataset(
    const std::filesystem::path &filepath,
    const DatasetSchema &schema);

std::vector<double> extract_target(
    const Dataset &dataset,
    const DatasetSchema &schema);

void save_dataset_stats(
    const Dataset &dataset,
    const Dataset &train,
    const Dataset &test,
    const DatasetSchema &schema,
    const RowSplit &split,
    double test_size,
    std::uint32_t random_state,
    const std::filesystem::path &filepath);