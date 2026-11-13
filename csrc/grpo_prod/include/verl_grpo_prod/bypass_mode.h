// Copyright 2025 Bytedance Ltd. and/or its affiliates
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// C++/libtorch port of Alkera's production policy-loss entry point
// (verl/trainer/ppo/core_algos.py::compute_policy_loss_bypass_mode) and of
// rollout_corr_helper.py::apply_bypass_mode.
#pragma once

#include <optional>
#include <string>
#include <unordered_map>

#include <torch/torch.h>

#include "verl_core_algos/core_algos.h"
#include "verl_data_proto/tensor_batch.h"
#include "verl_rollout_corr/rollout_corr_helper.h"

namespace verl_grpo_prod {

// algorithm.rollout_correction (RolloutCorrectionConfig). Defaults follow the
// generated Alkera yaml (rollout_is: null, rollout_rs: null, loss_type: ppo_clip).
struct RolloutCorrectionConfig {
  std::optional<std::string> rollout_is = std::nullopt;
  std::optional<verl_rollout_corr::ThresholdSpec> rollout_is_threshold = verl_rollout_corr::ThresholdSpec(2.0);
  bool rollout_is_batch_normalize = false;
  std::optional<std::string> rollout_rs = std::nullopt;
  std::optional<verl_rollout_corr::ThresholdSpec> rollout_rs_threshold = std::nullopt;
  bool bypass_mode = false;
  std::string loss_type = "ppo_clip";  // "ppo_clip" | "reinforce"
};

struct BypassLossResult {
  torch::Tensor pg_loss;                                // scalar; differentiable w.r.t. log_prob
  std::unordered_map<std::string, double> metrics;      // actor/* + rollout_corr/*
};

// compute_policy_loss_bypass_mode. `old_log_prob` is the rollout log-prob
// (bypass semantics). Loss aggregation + clip settings come from `config`
// (loss_agg_mode, agg_opts == config.global_batch_info). The rollout
// correction (IS weights / RS mask / metrics) is computed under no_grad; for
// ppo_clip the IS weights are NOT applied (matching Python), for reinforce
// they are. `rollout_is_weights` (arg of the Python fn) is ignored, as there.
BypassLossResult compute_policy_loss_bypass_mode(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                                 const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                                 const verl_core_algos::PolicyLossConfig& config,
                                                 const RolloutCorrectionConfig& rollout_corr);

// Result of apply_bypass_mode: the Python version mutates `batch` and the
// actor's policy_loss config; here the batch is mutated in place and the
// resulting policy-loss settings are returned.
struct BypassModeSetup {
  std::string loss_mode;                        // always "bypass_mode"
  std::optional<RolloutCorrectionConfig> rollout_correction;
};

// apply_bypass_mode: batch["old_log_probs"] = batch["rollout_log_probs"].
// Throws if "rollout_log_probs" is absent (same message as Python).
BypassModeSetup apply_bypass_mode(verl_data_proto::TensorBatch& batch,
                                  const std::optional<RolloutCorrectionConfig>& rollout_corr_config = std::nullopt);

// compute_rollout_correction_and_add_to_batch (decoupled mode): updates
// batch["response_mask"] with the rejection mask, and adds
// "rollout_is_weights" when IS is enabled. Returns the metrics.
std::unordered_map<std::string, double> compute_rollout_correction_and_add_to_batch(
    verl_data_proto::TensorBatch& batch, const RolloutCorrectionConfig& rollout_corr_config);

}  // namespace verl_grpo_prod
