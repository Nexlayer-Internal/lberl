// Copyright 2025 Bytedance Ltd. and/or its affiliates
// Licensed under the Apache License, Version 2.0 (see bypass_mode.h).
#include "verl_grpo_prod/bypass_mode.h"

#include <stdexcept>

namespace verl_grpo_prod {

BypassLossResult compute_policy_loss_bypass_mode(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                                 const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                                 const verl_core_algos::PolicyLossConfig& config,
                                                 const RolloutCorrectionConfig& rc) {
  // In bypass mode old_log_prob IS rollout_log_prob.
  const torch::Tensor& rollout_log_prob = old_log_prob;

  // Packed layout (flat [T] streams + cu_seqlens in agg_opts): sequence-level rollout-correction ops run per segment.
  std::optional<verl_rollout_corr::PackedScope> packed;
  verl_rollout_corr::RolloutCorrectionResult corr;
  {
    torch::NoGradGuard no_grad;
    if (config.agg_opts.cu_seqlens.has_value()) packed.emplace(*config.agg_opts.cu_seqlens, log_prob.device());
    corr = verl_rollout_corr::compute_rollout_correction_and_rejection_mask(
        /*old_log_prob=*/log_prob, /*rollout_log_prob=*/rollout_log_prob, response_mask, rc.rollout_is,
        rc.rollout_is_threshold, rc.rollout_is_batch_normalize, rc.rollout_rs, rc.rollout_rs_threshold);
  }
  const torch::Tensor& effective_mask = corr.modified_response_mask;

  BypassLossResult out;
  if (rc.loss_type == "reinforce") {
    auto r = verl_core_algos::compute_policy_loss_reinforce(rollout_log_prob, log_prob, advantages, effective_mask,
                                                            config.loss_agg_mode, config.agg_opts,
                                                            corr.rollout_is_weights);
    out.pg_loss = r.pg_loss;
    out.metrics["actor/ppo_kl"] = r.ppo_kl;
  } else if (rc.loss_type == "ppo_clip") {
    // IS weights deliberately NOT applied: the PPO ratio already is pi/pi_rollout.
    auto r = verl_core_algos::compute_policy_loss_vanilla(rollout_log_prob, log_prob, advantages, effective_mask,
                                                          config, std::nullopt);
    out.pg_loss = r.pg_loss;
    out.metrics["actor/pg_clipfrac"] = r.pg_clipfrac;
    out.metrics["actor/ppo_kl"] = r.ppo_kl;
    out.metrics["actor/pg_clipfrac_lower"] = r.pg_clipfrac_lower;
  } else {
    throw std::invalid_argument("Invalid loss_type: " + rc.loss_type + ". Must be 'reinforce' or 'ppo_clip'.");
  }

  for (const auto& kv : corr.metrics) out.metrics[kv.first] = kv.second;
  return out;
}

BypassModeSetup apply_bypass_mode(verl_data_proto::TensorBatch& batch,
                                  const std::optional<RolloutCorrectionConfig>& rollout_corr_config) {
  if (!batch.contains("rollout_log_probs")) {
    throw std::invalid_argument(
        "bypass_mode=True requires rollout_log_probs in batch. "
        "Ensure rollout worker is configured to calculate_log_probs=true.");
  }
  // Zero-cost substitution (2 policies instead of 3). Same tensor object, as in Python.
  verl_data_proto::TensorBatch update = verl_data_proto::TensorBatch::from_dict(
      {{"old_log_probs", batch.at("rollout_log_probs")}}, batch.batch_size());
  // batch["old_log_probs"] = ...: overwrite if present, else add.
  if (batch.contains("old_log_probs")) batch.pop({"old_log_probs"});
  batch.union_with(update);
  return {"bypass_mode", rollout_corr_config};
}

std::unordered_map<std::string, double> compute_rollout_correction_and_add_to_batch(
    verl_data_proto::TensorBatch& batch, const RolloutCorrectionConfig& rc) {
  auto corr = verl_rollout_corr::compute_rollout_correction_and_rejection_mask(
      batch.at("old_log_probs"), batch.at("rollout_log_probs"), batch.at("response_mask"), rc.rollout_is,
      rc.rollout_is_threshold, rc.rollout_is_batch_normalize, rc.rollout_rs, rc.rollout_rs_threshold);
  // ALWAYS update response_mask with the rejection applied.
  batch.pop({"response_mask"});
  batch.union_with(verl_data_proto::TensorBatch::from_dict({{"response_mask", corr.modified_response_mask}},
                                                           batch.batch_size()));
  if (corr.rollout_is_weights.has_value()) {
    if (batch.contains("rollout_is_weights")) batch.pop({"rollout_is_weights"});
    batch.union_with(verl_data_proto::TensorBatch::from_dict({{"rollout_is_weights", *corr.rollout_is_weights}},
                                                             batch.batch_size()));
  }
  return corr.metrics;
}

}  // namespace verl_grpo_prod
