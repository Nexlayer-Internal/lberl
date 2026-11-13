// Copyright 2025 Bytedance Ltd. and/or its affiliates
// Licensed under the Apache License, Version 2.0 (see analytic_grad.h).
#include "verl_grpo_prod/analytic_grad.h"

#include <stdexcept>

namespace verl_grpo_prod {

using verl_core_algos::AggLossOptions;
using verl_core_algos::LossAggMode;
using verl_core_algos::PolicyLossConfig;

torch::Tensor agg_loss_grad_coeff(const torch::Tensor& loss_mask, LossAggMode mode, const AggLossOptions& opts,
                                  torch::ScalarType dtype) {
  torch::NoGradGuard ng;
  torch::Tensor mask = loss_mask.to(dtype);
  std::optional<verl_core_algos::SeqLayout> layout;
  if (opts.cu_seqlens.has_value()) layout = verl_core_algos::SeqLayout::from_cu(*opts.cu_seqlens, loss_mask.device());
  auto row_sum = [&](const torch::Tensor& x) { return layout ? layout->seq_sum(x) : x.sum(-1); };
  // per-sequence coefficient -> per-token coefficient
  auto expand = [&](const torch::Tensor& per_seq) { return layout ? layout->expand(per_seq) : per_seq.unsqueeze(-1); };
  const double dp = static_cast<double>(opts.dp_size);
  switch (mode) {
    case LossAggMode::kTokenMean: {
      double n;
      if (opts.batch_num_tokens.has_value()) {
        n = *opts.batch_num_tokens;
      } else {
        TORCH_CHECK(opts.dp_size <= 1, "(global) batch_num_tokens is required when dp_size > 1");
        n = loss_mask.sum().item<double>();
      }
      // masked_sum(v, m) = sum(where(m!=0, v, 0) * m): d/dv = m
      // where() in masked_sum zeroes the gradient of masked entries even when 1/n is inf/NaN (all-masked batch)
      return torch::where(mask != 0, mask / n * dp, torch::zeros_like(mask));
    }
    case LossAggMode::kSeqMeanTokenSum:
    case LossAggMode::kSeqMeanTokenSumNorm: {
      torch::Tensor seq_mask = (row_sum(loss_mask) > 0).to(dtype);
      double gbs;
      if (opts.global_batch_size.has_value()) {
        gbs = *opts.global_batch_size;
      } else {
        TORCH_CHECK(opts.dp_size <= 1, "global_batch_size is required when dp_size > 1");
        gbs = seq_mask.sum().item<double>();
      }
      torch::Tensor per_seq = torch::where(seq_mask != 0, seq_mask / gbs * dp, torch::zeros_like(seq_mask));
      torch::Tensor c = mask * expand(per_seq);
      if (mode == LossAggMode::kSeqMeanTokenSumNorm) {
        TORCH_CHECK(!layout || opts.loss_scale_factor.has_value(),
                    "packed layout has no padded width: seq-mean-token-sum-norm requires loss_scale_factor");
        double lsf = opts.loss_scale_factor.has_value() ? *opts.loss_scale_factor
                                                        : static_cast<double>(loss_mask.size(-1));
        c = c / lsf;
      }
      return c;
    }
    case LossAggMode::kSeqMeanTokenMean: {
      torch::Tensor cnt = row_sum(loss_mask);
      torch::Tensor seq_mask = (cnt > 0).to(dtype);
      double gbs;
      if (opts.global_batch_size.has_value()) {
        gbs = *opts.global_batch_size;
      } else {
        TORCH_CHECK(opts.dp_size <= 1, "global_batch_size is required when dp_size > 1");
        gbs = seq_mask.sum().item<double>();
      }
      // loss_b = (sum_t v*m)/(cnt+1e-8); total = masked_sum(loss_b, seq_mask)/gbs*dp
      torch::Tensor per_seq = torch::where(seq_mask != 0, seq_mask / gbs * dp / (cnt.to(dtype) + 1e-8),
                                           torch::zeros_like(seq_mask));
      return mask * expand(per_seq);
    }
  }
  throw std::invalid_argument("Unhandled LossAggMode");
}

torch::Tensor policy_loss_vanilla_token_grad(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                             const torch::Tensor& advantages, const PolicyLossConfig& config,
                                             const std::optional<torch::Tensor>& rollout_is_weights) {
  torch::NoGradGuard ng;
  const double clip_ratio = config.clip_ratio;
  const double lo = config.clip_ratio_low.value_or(clip_ratio);
  const double hi = config.clip_ratio_high.value_or(clip_ratio);
  const double c = config.clip_ratio_c;
  TORCH_CHECK(c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0, but get the value: ", c, ".");

  torch::Tensor n_raw = log_prob - old_log_prob;
  torch::Tensor n_mask = ((n_raw >= -20.0) & (n_raw <= 20.0)).to(n_raw.scalar_type());  // clamp bwd: closed interval
  torch::Tensor n = torch::clamp(n_raw, -20.0, 20.0);
  torch::Tensor ratio = torch::exp(n);
  torch::Tensor dratio = ratio * n_mask;  // d ratio / d log_prob

  torch::Tensor pg1 = -advantages * ratio;
  torch::Tensor cr = torch::clamp(ratio, 1 - lo, 1 + hi);
  torch::Tensor cr_mask = torch::eq(cr, ratio).to(ratio.scalar_type());  // clamp bwd mask (closed interval)
  torch::Tensor pg2 = -advantages * cr;
  torch::Tensor half = torch::full({}, 0.5, ratio.options());
  torch::Tensor one = torch::ones({}, ratio.options());
  torch::Tensor zero = torch::zeros({}, ratio.options());
  // torch.maximum(pg1, pg2): grad split 0.5/0.5 on exact ties.
  torch::Tensor w1 = torch::where(pg1 > pg2, one, torch::where(pg1 == pg2, half, zero));
  torch::Tensor w2 = torch::where(pg2 > pg1, one, torch::where(pg1 == pg2, half, zero));
  torch::Tensor clip1 = torch::maximum(pg1, pg2);
  torch::Tensor dclip1 = (w1 * (-advantages) + w2 * (-advantages) * cr_mask) * dratio;
  // torch.min(pg3, clip1): gradient only reaches clip1; 0.5 on exact ties.
  torch::Tensor pg3 = -advantages * c;
  torch::Tensor wmin = torch::where(clip1 < pg3, one, torch::where(clip1 == pg3, half, zero));
  torch::Tensor dpg = torch::where(advantages < 0, wmin * dclip1, dclip1);
  if (rollout_is_weights.has_value()) dpg = dpg * (*rollout_is_weights);
  return dpg;
}

torch::Tensor policy_loss_reinforce_token_grad(const torch::Tensor& advantages,
                                               const std::optional<torch::Tensor>& rollout_is_weights) {
  torch::NoGradGuard ng;
  return rollout_is_weights.has_value() ? -advantages * (*rollout_is_weights) : -advantages;
}

torch::Tensor policy_loss_vanilla_grad(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                       const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                       const PolicyLossConfig& config,
                                       const std::optional<torch::Tensor>& rollout_is_weights) {
  return policy_loss_vanilla_token_grad(old_log_prob, log_prob, advantages, config, rollout_is_weights) *
         agg_loss_grad_coeff(response_mask, config.loss_agg_mode, config.agg_opts, log_prob.scalar_type());
}

torch::Tensor policy_loss_reinforce_grad(const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                         LossAggMode mode, const AggLossOptions& opts,
                                         const std::optional<torch::Tensor>& rollout_is_weights) {
  return policy_loss_reinforce_token_grad(advantages, rollout_is_weights) *
         agg_loss_grad_coeff(response_mask, mode, opts, advantages.scalar_type());
}

torch::Tensor policy_loss_bypass_mode_grad(const torch::Tensor& old_log_prob, const torch::Tensor& log_prob,
                                           const torch::Tensor& advantages, const torch::Tensor& response_mask,
                                           const PolicyLossConfig& config, const RolloutCorrectionConfig& rc) {
  torch::NoGradGuard ng;
  std::optional<verl_rollout_corr::PackedScope> packed;
  if (config.agg_opts.cu_seqlens.has_value()) packed.emplace(*config.agg_opts.cu_seqlens, log_prob.device());
  auto corr = verl_rollout_corr::compute_rollout_correction_and_rejection_mask(
      log_prob, old_log_prob, response_mask, rc.rollout_is, rc.rollout_is_threshold, rc.rollout_is_batch_normalize,
      rc.rollout_rs, rc.rollout_rs_threshold);
  if (rc.loss_type == "reinforce") {
    return policy_loss_reinforce_grad(advantages, corr.modified_response_mask, config.loss_agg_mode, config.agg_opts,
                                      corr.rollout_is_weights);
  }
  if (rc.loss_type == "ppo_clip") {
    return policy_loss_vanilla_grad(old_log_prob, log_prob, advantages, corr.modified_response_mask, config,
                                    std::nullopt);
  }
  throw std::invalid_argument("Invalid loss_type: " + rc.loss_type + ". Must be 'reinforce' or 'ppo_clip'.");
}

torch::Tensor kl_penalty_token_grad(const torch::Tensor& logprob, const torch::Tensor& ref_logprob,
                                    const std::string& kind_in) {
  torch::NoGradGuard ng;
  const bool plus = !kind_in.empty() && kind_in.back() == '+';
  const std::string kind = plus ? kind_in.substr(0, kind_in.size() - 1) : kind_in;
  torch::Tensor diff = logprob - ref_logprob;
  const bool is_k2 = kind == "mse" || kind == "k2";
  if (plus && !is_k2) {
    // straight-through: forward value of `kind`, gradient of the k2 backward score 0.5*(lp-ref)^2.
    if (kind != "kl" && kind != "k1" && kind != "abs" && kind != "low_var_kl" && kind != "k3") {
      throw std::runtime_error("kl_penalty_token_grad: unknown kl_penalty kind '" + kind_in + "'");
    }
    return diff;
  }
  if (kind == "kl" || kind == "k1") return torch::ones_like(diff);
  if (kind == "abs") return torch::sign(diff);  // abs backward = sign (0 at 0)
  if (is_k2) return diff;
  if (kind == "low_var_kl" || kind == "k3") {
    torch::Tensor k_raw = ref_logprob - logprob;
    torch::Tensor in_mask = ((k_raw >= -20) & (k_raw <= 20)).to(diff.scalar_type());
    torch::Tensor k = torch::clamp(k_raw, -20, 20);
    torch::Tensor ratio = torch::exp(k);
    torch::Tensor kld = ratio - k - 1;
    torch::Tensor out_mask = ((kld >= -10) & (kld <= 10)).to(diff.scalar_type());
    // d kld / d logprob = (ratio - 1) * dk/dlogprob = -(ratio - 1)
    // expm1 keeps the (ratio - 1) cancellation accurate for small |k| (autograd forms exp(k) - 1 in two steps).
    return -torch::expm1(k) * in_mask * out_mask;
  }
  throw std::runtime_error("kl_penalty_token_grad: unknown kl_penalty kind '" + kind_in + "'");
}

torch::Tensor kl_loss_grad(const torch::Tensor& logprob, const torch::Tensor& ref_logprob,
                           const torch::Tensor& response_mask, const std::string& kind, LossAggMode mode,
                           const AggLossOptions& opts, double coef) {
  return kl_penalty_token_grad(logprob, ref_logprob, kind) *
         agg_loss_grad_coeff(response_mask, mode, opts, logprob.scalar_type()) * coef;
}

}  // namespace verl_grpo_prod
