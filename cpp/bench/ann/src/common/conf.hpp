/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "util.hpp"

#include <iostream>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace cuvs::bench {

class configuration {
 public:
  struct index {
    std::string name;
    std::string algo;
    nlohmann::json build_param;
    std::string file;

    int batch_size;
    int k;
    std::vector<nlohmann::json> search_params;
    /** Range mode: the name of the dataset radius to search with (search_basic_param.radius). */
    std::optional<std::string> range_radius{std::nullopt};
  };

  /** One named radius of a range-search dataset. */
  struct range_radius_conf {
    std::string name;
    /** The radius of every query, or empty if `radii_file` gives one per query. */
    std::optional<float> radius{std::nullopt};
    /** A [n_queries, 1] float32 .fbin with the radius of each query. */
    std::optional<std::string> radii_file{std::nullopt};
    /** The range ground truth of the queries at this radius (big-ann-benchmarks range format). */
    std::string groundtruth_file;
  };

  /** The `range` block of a dataset: what the range-search mode needs. */
  struct range_conf {
    /**
     * Pairs whose distance is within this tolerance of the radius count either way: a pair is a
     * miss only if it is inside the radius by more than the tolerance, and a false positive only
     * if it is outside by more than the tolerance.
     */
    double tie_tolerance{0.0};
    double eta{0.0};  ///< the ground truth's eta widening (written with it; 0: none)
    /** Queries of the range mode, if not the dataset's query file (e.g. float queries for a half
     * base set). */
    std::optional<std::string> query_file{std::nullopt};
    std::vector<range_radius_conf> radii;
    /** Tuning queries and their ground truth at the loosest radius, for algorithms that
     * calibrate at build time. */
    std::optional<std::string> tune_query_file{std::nullopt};
    std::optional<std::string> tune_groundtruth_file{std::nullopt};
  };

  struct dataset_conf {
    std::string name;
    std::string base_file;
    // use only a subset of base_file,
    // the range of rows is [subset_first_row, subset_first_row + subset_size)
    // however, subset_size = 0 means using all rows after subset_first_row
    // that is, the subset is [subset_first_row, #rows in base_file)
    uint32_t subset_first_row{0};
    uint32_t subset_size{0};
    std::string query_file;
    std::string distance;
    std::optional<std::string> groundtruth_neighbors_file{std::nullopt};

    // data type of input dataset, possible values ["float", "int8", "uint8"]
    std::string dtype;

    std::optional<double> filtering_rate{std::nullopt};

    std::optional<range_conf> range{std::nullopt};
  };

  [[nodiscard]] inline auto get_dataset_conf() const -> const dataset_conf&
  {
    return dataset_conf_;
  }
  [[nodiscard]] inline auto get_dataset_conf() -> dataset_conf& { return dataset_conf_; }
  [[nodiscard]] inline auto get_indices() const -> const std::vector<index>& { return indices_; };
  [[nodiscard]] inline auto get_indices() -> std::vector<index>& { return indices_; };

  /** The benchmark initializes the configuration once and has a chance to modify it during the
   * setup. */
  static inline auto initialize(std::istream& conf_stream,
                                std::string data_prefix,
                                std::string index_prefix) -> configuration&
  {
    singleton_ =
      std::unique_ptr<configuration>(new configuration{conf_stream, data_prefix, index_prefix});
    return *singleton_;
  }

  /** Any algorithm can access the benchmark configuration as an immutable context. */
  [[nodiscard]] static inline auto singleton() -> const configuration& { return *singleton_; }

 private:
  explicit inline configuration(std::istream& conf_stream,
                                std::string data_prefix,
                                std::string index_prefix)
  {
    // to enable comments in json
    auto conf = nlohmann::json::parse(conf_stream, nullptr, true, true);

    parse_dataset(conf.at("dataset"), data_prefix);
    parse_index(conf.at("index"), conf.at("search_basic_param"), index_prefix);
  }

  inline void parse_dataset(const nlohmann::json& conf, std::string data_prefix)
  {
    dataset_conf_.name       = conf.at("name");
    dataset_conf_.base_file  = combine_path(data_prefix, conf.at("base_file"));
    dataset_conf_.query_file = combine_path(data_prefix, conf.at("query_file"));
    dataset_conf_.distance   = conf.at("distance");
    if (conf.contains("filtering_rate")) {
      dataset_conf_.filtering_rate.emplace(conf.at("filtering_rate"));
    }

    if (conf.contains("groundtruth_neighbors_file")) {
      dataset_conf_.groundtruth_neighbors_file =
        combine_path(data_prefix, conf.at("groundtruth_neighbors_file"));
    }
    if (conf.contains("range")) { parse_range(conf.at("range"), data_prefix); }
    if (conf.contains("subset_first_row")) {
      dataset_conf_.subset_first_row = conf.at("subset_first_row");
    }
    if (conf.contains("subset_size")) { dataset_conf_.subset_size = conf.at("subset_size"); }

    if (conf.contains("dtype")) {
      dataset_conf_.dtype = conf.at("dtype");
    } else {
      auto filename = dataset_conf_.base_file;
      if (filename.size() > 6 && filename.compare(filename.size() - 6, 6, "f16bin") == 0) {
        dataset_conf_.dtype = "half";
      } else if (filename.size() > 9 &&
                 filename.compare(filename.size() - 9, 9, "fp16.fbin") == 0) {
        dataset_conf_.dtype = "half";
      } else if (filename.size() > 4 && filename.compare(filename.size() - 4, 4, "fbin") == 0) {
        dataset_conf_.dtype = "float";
      } else if (filename.size() > 5 && filename.compare(filename.size() - 5, 5, "u8bin") == 0) {
        dataset_conf_.dtype = "uint8";
      } else if (filename.size() > 5 && filename.compare(filename.size() - 5, 5, "i8bin") == 0) {
        dataset_conf_.dtype = "int8";
      } else {
        log_error("Could not determine data type of the dataset %s", filename.c_str());
      }
    }
  }
  inline void parse_range(const nlohmann::json& conf, const std::string& data_prefix)
  {
    range_conf r;
    if (conf.contains("tie_tolerance")) { r.tie_tolerance = conf.at("tie_tolerance"); }
    if (conf.contains("eta")) { r.eta = conf.at("eta"); }
    if (conf.contains("query_file")) {
      r.query_file = combine_path(data_prefix, conf.at("query_file"));
    }
    if (conf.contains("tune_query_file")) {
      r.tune_query_file = combine_path(data_prefix, conf.at("tune_query_file"));
    }
    if (conf.contains("tune_groundtruth_file")) {
      r.tune_groundtruth_file = combine_path(data_prefix, conf.at("tune_groundtruth_file"));
    }
    for (const auto& rc : conf.at("radii")) {
      range_radius_conf c;
      c.name             = rc.at("name");
      c.groundtruth_file = combine_path(data_prefix, rc.at("groundtruth_file"));
      if (rc.contains("radius")) { c.radius = rc.at("radius").get<float>(); }
      if (rc.contains("radii_file")) {
        c.radii_file = combine_path(data_prefix, rc.at("radii_file"));
      }
      r.radii.push_back(std::move(c));
    }
    dataset_conf_.range = std::move(r);
  }

  inline void parse_index(const nlohmann::json& index_conf,
                          const nlohmann::json& search_basic_conf,
                          std::string index_prefix)
  {
    const int batch_size = search_basic_conf.at("batch_size");
    const int k          = search_basic_conf.at("k");
    std::optional<std::string> range_radius{std::nullopt};
    if (search_basic_conf.contains("radius")) {
      range_radius = search_basic_conf.at("radius").get<std::string>();
    }

    for (const auto& conf : index_conf) {
      index index;
      index.name         = conf.at("name");
      index.algo         = conf.at("algo");
      index.build_param  = conf.at("build_param");
      index.file         = combine_path(index_prefix, conf.at("file"));
      index.batch_size   = batch_size;
      index.k            = k;
      index.range_radius = range_radius;

      for (auto param : conf.at("search_params")) {
        /*  ### Special parameters for backward compatibility ###

          - Local values of `k` and `n_queries` take priority.
          - The legacy "batch_size" renamed to `n_queries`.
          - Basic search params are used otherwise.
        */
        if (!param.contains("k")) { param["k"] = k; }
        if (!param.contains("n_queries")) {
          if (param.contains("batch_size")) {
            param["n_queries"] = param["batch_size"];
            param.erase("batch_size");
          } else {
            param["n_queries"] = batch_size;
          }
        }
        index.search_params.push_back(param);
      }

      indices_.push_back(index);
    }
  }

  dataset_conf dataset_conf_;
  std::vector<index> indices_;

  static inline std::unique_ptr<configuration> singleton_ = nullptr;
};

}  // namespace cuvs::bench
