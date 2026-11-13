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
// C++/libtorch port of Alkera's production advantage path
// (verl/trainer/main_ppo_sync.py): compute_advantage_for_multi_trajectories,
// _add_process_advantages, the process-reward metrics and
// PPOTrainer._apply_curriculum_advantage_weights (with its EMA state).
#pragma once

#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <torch/torch.h>

namespace verl_grpo_prod {

// GRPO outcome advantage with string group ids (data.non_tensor_batch["uid"]).
// Thin wrapper over verl_core_algos::compute_grpo_outcome_advantage.
std::pair<torch::Tensor, torch::Tensor> compute_grpo_outcome_advantage_uid(
    const torch::Tensor& token_level_rewards, const torch::Tensor& response_mask,
    const std::vector<std::string>& uid, double epsilon = 1e-6, bool norm_adv_by_std_in_grpo = true);

// Final-session selection: key "{uid}_{session}_{index}" (rsplit('_', 2)); the row
// with the largest `index` per "{uid}_{session}" wins (first row wins ties,
// exactly like Python's strict `<`).
struct FinalSessions {
  std::vector<int64_t> final_indices;      // row index of each session's final output (session first-seen order)
  std::vector<int64_t> row_to_local_index; // per batch row: position of its session in final_indices
  std::vector<std::string> row_session_keys;
  // (session_key -> (output_index, row_index)) in first-seen order, used by curriculum weighting.
  std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> sessions;
};
FinalSessions select_final_sessions(const std::vector<std::string>& batch_keys);

// compute_advantage_for_multi_trajectories for adv_estimator == GRPO.
// (Non-GRPO estimators delegate to compute_advantage() in Python and are NOT ported.)
//   uid:         data.non_tensor_batch["uid"], one per row (group id for GRPO normalisation)
//   batch_keys:  KVBatchMeta.keys, "{uid}_{session}_{index}"
//   process_advantages: optional data.batch["process_advantages"]
struct MultiTrajAdvantageResult {
  torch::Tensor advantages;  // (bsz, L)
  torch::Tensor returns;     // (bsz, L)
};
MultiTrajAdvantageResult compute_advantage_for_multi_trajectories(
    const torch::Tensor& token_level_rewards, const torch::Tensor& response_mask, const std::vector<std::string>& uid,
    const std::vector<std::string>& batch_keys, bool norm_adv_by_std_in_grpo = true, double epsilon = 1e-6,
    const std::optional<torch::Tensor>& process_advantages = std::nullopt,
    // Packed layout: token_level_rewards / response_mask / process_advantages are flat [T] streams delimited by
    // cu_seqlens [B+1]; the returned advantages/returns are [T] too. Same numbers as the padded path.
    const std::optional<torch::Tensor>& cu_seqlens = std::nullopt);

// _add_process_advantages: adv += process_adv * response_mask (also for returns).
void add_process_advantages(torch::Tensor& advantages, torch::Tensor& returns,
                            const torch::Tensor& process_advantages, const torch::Tensor& response_mask);

// metrics process_reward/token_ratio and process_reward/advantage_mean (from _compute_advantage).
std::unordered_map<std::string, double> process_reward_metrics(const torch::Tensor& process_advantages,
                                                               const torch::Tensor& response_mask);

// algorithm.curriculum.* (defaults as in Python's config.get(...)).
struct CurriculumConfig {
  double ema_decay = 0.75;
  int64_t min_observations = 2;
  double lower_success_rate = 0.05;
  double upper_success_rate = 0.85;
  double inactive_weight = 0.25;
};

// PPOTrainer._curriculum_success_ema / _curriculum_observations.
struct CurriculumState {
  std::map<std::string, double> success_ema;
  std::map<std::string, int64_t> observations;
};

// _apply_curriculum_advantage_weights: scales advantages/returns in place by
// static_weight * dynamic_weight(task) and returns the curriculum/* metrics.
std::unordered_map<std::string, double> apply_curriculum_advantage_weights(
    torch::Tensor& advantages, torch::Tensor& returns, const std::vector<std::string>& batch_keys,
    const std::vector<std::string>& task_ids, const std::vector<double>& static_weights,
    const std::vector<double>& base_reward_scores, const CurriculumConfig& config, CurriculumState& state,
    const std::optional<torch::Tensor>& cu_seqlens = std::nullopt);  // packed: advantages/returns are [T]

// The advantage stage of PPOTrainer._compute_advantage after the TransferQueue fetch
// (use_kl_in_reward=False path): token_level_rewards == rm_scores -> multi-trajectory GRPO ->
// process-reward metrics -> optional curriculum weighting.
struct AdvantageStageInputs {
  torch::Tensor rm_scores;       // token_level_scores (bsz, L)
  torch::Tensor response_mask;   // (bsz, L)
  std::vector<std::string> uid;
  std::vector<std::string> batch_keys;
  std::optional<torch::Tensor> process_advantages;
  bool norm_adv_by_std_in_grpo = true;
  // curriculum (empty optional => disabled)
  std::optional<CurriculumConfig> curriculum;
  std::vector<std::string> curriculum_task_ids;
  std::vector<double> curriculum_static_weights;
  std::vector<double> curriculum_base_reward_scores;
  std::optional<torch::Tensor> cu_seqlens;  // packed layout (see compute_advantage_for_multi_trajectories)
};
struct AdvantageStageResult {
  torch::Tensor advantages;
  torch::Tensor returns;
  std::unordered_map<std::string, double> metrics;
};
AdvantageStageResult compute_advantage_stage(const AdvantageStageInputs& in, CurriculumState& state);

}  // namespace verl_grpo_prod
