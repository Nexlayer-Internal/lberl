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
// Closed-form dL/d(log_prob) for the ported losses, so a trainer can run
// lm_head + log-prob in slices WITHOUT keeping logits/graphs and then apply
// these per-token coefficients in a recompute-per-slice backward:
//
//     d loss / d log_prob[b,t]  =  agg_coeff[b,t] * d(per-token loss)/d log_prob[b,t]
//
// * `*_token_grad` are purely elementwise (slice-safe): feed them any slice of
//   (old_log_prob, log_prob, advantages [, is_weights / ref_log_prob]).
// * `agg_loss_grad_coeff` needs the WHOLE loss_mask once (token counts, per-sequence counts) and is
//   sliceable afterwards; the full-batch helpers below just multiply the two.
// Tie semantics replicate PyTorch autograd exactly (torch.maximum/minimum split the gradient 0.5/0.5 on exact
// ties; clamp passes gradient on its closed interval), which matters at clip boundaries.
#pragma once

#include <optional>
#include <string>

#include <torch/torch.h>

#include "verl_core_algos/core_algos.h"
#include "verl_grpo_prod/bypass_mode.h"

namespace verl_grpo_prod {

// d agg_loss(loss_mat, loss_mask, mode, opts) / d loss_mat  (same shape as loss_mask, dtype `dtype`).
torch::Tensor agg_loss_grad_coeff(const torch::Tensor& loss_mask, verl_core_algos::LossAggMode mode,
                                  const verl_core_algos::AggLossOptions& opts, torch::ScalarType dtype = torch::kFloat);

// Elementwise d pg_losses / d log_prob for PPO-clip + dual-clip (compute_policy_loss_vanilla). Includes the
// optional rollout IS weights factor and the +-20 log-ratio clamp. Multiply by agg_loss_grad_coeff for dL/dlogprob.
torch::Tensor policy_loss_vanilla_token_grad(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                             const torch::Tensor& advantages,
                                             const verl_core_algos::PolicyLossConfig& config,
                                             const std::optional<torch::Tensor>& rollout_is_weights = std::nullopt);

// Elementwise d pg_losses / d log_prob for REINFORCE (= -A * w).
torch::Tensor policy_loss_reinforce_token_grad(const torch::Tensor& advantages,
                                               const std::optional<torch::Tensor>& rollout_is_weights = std::nullopt);

// Full-batch dL/d log_prob (== autograd of the matching compute_policy_loss_*).
torch::Tensor policy_loss_vanilla_grad(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                       const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                       const verl_core_algos::PolicyLossConfig& config,
                                       const std::optional<torch::Tensor>& rollout_is_weights = std::nullopt);

torch::Tensor policy_loss_reinforce_grad(const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                         verl_core_algos::LossAggMode mode,
                                         const verl_core_algos::AggLossOptions& opts,
                                         const std::optional<torch::Tensor>& rollout_is_weights = std::nullopt);

// compute_policy_loss_bypass_mode: runs the (no-grad) rollout correction to get the effective mask / IS weights,
// then dispatches on loss_type exactly like the loss. Returns dL/d log_prob.
torch::Tensor policy_loss_bypass_mode_grad(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                           const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                           const verl_core_algos::PolicyLossConfig& config,
                                           const RolloutCorrectionConfig& rollout_corr);

// Elementwise d kl_penalty(logprob, ref, kind) / d logprob. kinds: k1/kl, abs, k2/mse, k3/low_var_kl and the
// straight-through "+" variants (gradient of the k2 backward score).
torch::Tensor kl_penalty_token_grad(const torch::Tensor& logprob, const torch::Tensor& ref_logprob,
                                    const std::string& kl_penalty_kind);

// d ( coef * agg_loss(kl_penalty(logprob, ref), mask, mode) ) / d logprob.
torch::Tensor kl_loss_grad(const torch::Tensor& logprob, const torch::Tensor& ref_logprob,
                           const torch::Tensor& response_mask, const std::string& kl_penalty_kind,
                           verl_core_algos::LossAggMode mode, const verl_core_algos::AggLossOptions& opts,
                           double coef = 1.0);

}  // namespace verl_grpo_prod
