// Copyright 2025 Bytedance Ltd. and/or its affiliates
// Licensed under the Apache License, Version 2.0 (see advantage.h).
#include "verl_grpo_prod/advantage.h"

#include <cmath>
#include <stdexcept>

#include "verl_core_algos/core_algos.h"
#include "verl_core_algos/seq_layout.h"

namespace verl_grpo_prod {

std::pair<torch::Tensor, torch::Tensor> compute_grpo_outcome_advantage_uid(
    const torch::Tensor& token_level_rewards, const torch::Tensor& response_mask,
    const std::vector<std::string>& uid, double epsilon, bool norm_adv_by_std_in_grpo) {
  std::unordered_map<std::string, int64_t> ids;
  std::vector<int64_t> index;
  index.reserve(uid.size());
  for (const auto& u : uid) {
    auto it = ids.emplace(u, static_cast<int64_t>(ids.size())).first;
    index.push_back(it->second);
  }
  auto r = verl_core_algos::compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, epsilon,
                                                           norm_adv_by_std_in_grpo);
  return {r.advantages, r.returns};
}

namespace {

// key.rsplit("_", 2) -> (uid, session_id, index); asserts 3 fields like Python.
struct KeyParts {
  std::string uid, session_id;
  int64_t index;
};
KeyParts parse_key(const std::string& key) {
  const size_t p2 = key.rfind('_');
  const size_t p1 = p2 == std::string::npos || p2 == 0 ? std::string::npos : key.rfind('_', p2 - 1);
  if (p2 == std::string::npos || p1 == std::string::npos) {
    throw std::invalid_argument("Unexpected key format: " + key);
  }
  KeyParts k;
  k.uid = key.substr(0, p1);
  k.session_id = key.substr(p1 + 1, p2 - p1 - 1);
  const std::string idx = key.substr(p2 + 1);
  try {
    size_t pos = 0;
    k.index = std::stoll(idx, &pos);
    if (pos != idx.size()) throw std::invalid_argument("trailing");
  } catch (const std::exception&) {
    throw std::invalid_argument("invalid literal for int() with base 10: '" + idx + "'");
  }
  return k;
}

}  // namespace

FinalSessions select_final_sessions(const std::vector<std::string>& batch_keys) {
  FinalSessions fs;
  std::unordered_map<std::string, size_t> pos;  // session_key -> index into fs.sessions
  for (size_t i = 0; i < batch_keys.size(); ++i) {
    KeyParts k = parse_key(batch_keys[i]);
    std::string session_key = k.uid + "_" + k.session_id;
    fs.row_session_keys.push_back(session_key);
    auto it = pos.find(session_key);
    if (it == pos.end()) {
      pos.emplace(session_key, fs.sessions.size());
      fs.sessions.push_back({session_key, {k.index, static_cast<int64_t>(i)}});
    } else if (fs.sessions[it->second].second.first < k.index) {
      fs.sessions[it->second].second = {k.index, static_cast<int64_t>(i)};
    }
  }
  for (const auto& s : fs.sessions) fs.final_indices.push_back(s.second.second);
  for (const auto& sk : fs.row_session_keys) fs.row_to_local_index.push_back(static_cast<int64_t>(pos.at(sk)));
  return fs;
}

void add_process_advantages(torch::Tensor& advantages, torch::Tensor& returns,
                            const torch::Tensor& process_advantages, const torch::Tensor& response_mask) {
  torch::Tensor pa = process_advantages * response_mask;
  advantages = advantages + pa;
  returns = returns + pa;
}

MultiTrajAdvantageResult compute_advantage_for_multi_trajectories(
    const torch::Tensor& token_level_rewards, const torch::Tensor& response_mask, const std::vector<std::string>& uid,
    const std::vector<std::string>& batch_keys, bool norm_adv_by_std_in_grpo, double epsilon,
    const std::optional<torch::Tensor>& process_advantages, const std::optional<torch::Tensor>& cu_seqlens) {
  torch::NoGradGuard no_grad;
  std::optional<verl_core_algos::SeqLayout> layout;
  if (cu_seqlens.has_value()) layout = verl_core_algos::SeqLayout::from_cu(*cu_seqlens, token_level_rewards.device());
  const int64_t bsz = layout ? layout->num_seqs() : token_level_rewards.size(0);
  TORCH_CHECK(static_cast<int64_t>(batch_keys.size()) == bsz && static_cast<int64_t>(uid.size()) == bsz,
              "batch_keys/uid must have one entry per row");

  FinalSessions fs = select_final_sessions(batch_keys);
  torch::Tensor final_idx = torch::tensor(fs.final_indices, torch::kLong).to(token_level_rewards.device());
  std::vector<std::string> final_uid;
  final_uid.reserve(fs.final_indices.size());
  for (int64_t r : fs.final_indices) final_uid.push_back(uid[r]);

  torch::Tensor final_scores;  // [n_final]
  if (!layout) {
    // select the final sessions and run GRPO over them (grouping by uid)
    torch::Tensor final_rewards = token_level_rewards.index_select(0, final_idx);
    torch::Tensor final_mask = response_mask.index_select(0, final_idx);
    auto adv = compute_grpo_outcome_advantage_uid(final_rewards, final_mask, final_uid, epsilon, norm_adv_by_std_in_grpo);
    // score of the first valid token of each final session (argmax of the mask; all-masked row -> col 0)
    torch::Tensor first_nnz = final_mask.argmax(/*dim=*/1);
    final_scores = adv.first.index({torch::arange(final_idx.size(0), first_nnz.options()), first_nnz});
  } else {
    // packed: per-row reward = segment sum; the padded path reads advantages[row, argmax(mask)] =
    // score * (row max of mask), which is 0 for an all-masked/empty row.
    torch::Tensor row_scores = layout->seq_sum(token_level_rewards);
    torch::Tensor scores = row_scores.index_select(0, final_idx);
    std::unordered_map<std::string, int64_t> ids;
    std::vector<int64_t> index;
    for (const auto& u : final_uid) index.push_back(ids.emplace(u, static_cast<int64_t>(ids.size())).first->second);
    torch::Tensor norm = verl_core_algos::grpo_normalize_scores(scores, index, epsilon, norm_adv_by_std_in_grpo);
    torch::Tensor mmax = layout->seq_max(response_mask.to(norm.scalar_type())).index_select(0, final_idx);
    mmax = torch::where(torch::isinf(mmax), torch::zeros_like(mmax), mmax);
    final_scores = norm * mmax;
  }

  // scatter the final scores to every row of its session
  torch::Tensor row_to_local = torch::tensor(fs.row_to_local_index, torch::kLong).to(final_scores.device());
  torch::Tensor per_row = final_scores.index_select(0, row_to_local);
  torch::Tensor scores = (layout ? layout->expand(per_row) : per_row.unsqueeze(-1)) * response_mask;

  torch::Tensor advantages = scores;
  torch::Tensor returns = scores;
  if (process_advantages.has_value()) {
    add_process_advantages(advantages, returns, *process_advantages, response_mask);
  }
  return {advantages, returns};
}

std::unordered_map<std::string, double> process_reward_metrics(const torch::Tensor& process_advantages,
                                                               const torch::Tensor& response_mask) {
  torch::Tensor pa = process_advantages * response_mask;
  torch::Tensor active = (pa != 0) & response_mask.to(torch::kBool);
  std::unordered_map<std::string, double> m;
  const double denom = std::max<double>(1.0, response_mask.sum().item<double>());
  m["process_reward/token_ratio"] = active.to(torch::kFloat).sum().item<double>() / denom;
  m["process_reward/advantage_mean"] = active.any().item<bool>() ? pa.index({active}).mean().item<double>() : 0.0;
  return m;
}

std::unordered_map<std::string, double> apply_curriculum_advantage_weights(
    torch::Tensor& advantages, torch::Tensor& returns, const std::vector<std::string>& batch_keys,
    const std::vector<std::string>& task_ids, const std::vector<double>& static_weights,
    const std::vector<double>& base_reward_scores, const CurriculumConfig& cfg, CurriculumState& state,
    const std::optional<torch::Tensor>& cu_seqlens) {
  std::optional<verl_core_algos::SeqLayout> layout;
  if (cu_seqlens.has_value()) layout = verl_core_algos::SeqLayout::from_cu(*cu_seqlens, advantages.device());
  const int64_t rows = layout ? layout->num_seqs() : advantages.size(0);
  if (static_cast<int64_t>(task_ids.size()) != rows || static_cast<int64_t>(static_weights.size()) != rows ||
      static_cast<int64_t>(base_reward_scores.size()) != rows) {
    throw std::invalid_argument("curriculum metadata does not align with rollout rows");
  }

  FinalSessions fs = select_final_sessions(batch_keys);

  // outcomes_by_task (insertion-ordered by first final session, like Python's defaultdict)
  std::vector<std::string> task_order;
  std::unordered_map<std::string, std::vector<double>> outcomes_by_task;
  for (const auto& s : fs.sessions) {
    const int64_t row = s.second.second;
    const std::string& task = task_ids[row];
    if (!outcomes_by_task.count(task)) task_order.push_back(task);
    outcomes_by_task[task].push_back(base_reward_scores[row] > 0 ? 1.0 : 0.0);
  }

  if (!(0 <= cfg.ema_decay && cfg.ema_decay < 1)) {
    throw std::invalid_argument("algorithm.curriculum.ema_decay must be in [0, 1)");
  }
  if (!(0 <= cfg.lower_success_rate && cfg.lower_success_rate < cfg.upper_success_rate &&
        cfg.upper_success_rate <= 1)) {
    throw std::invalid_argument("algorithm.curriculum success-rate thresholds are invalid");
  }
  if (cfg.inactive_weight < 0) {
    throw std::invalid_argument("algorithm.curriculum.inactive_weight must be non-negative");
  }

  std::unordered_map<std::string, double> dynamic_by_task;
  std::vector<double> task_dynamic_weights, batch_success_rates;
  for (const auto& task : task_order) {
    const auto& outcomes = outcomes_by_task[task];
    double sum = 0.0;
    for (double o : outcomes) sum += o;
    const double current_rate = sum / static_cast<double>(outcomes.size());
    auto prev = state.success_ema.find(task);
    const double ema = prev == state.success_ema.end()
                           ? current_rate
                           : cfg.ema_decay * prev->second + (1 - cfg.ema_decay) * current_rate;
    state.success_ema[task] = ema;
    const int64_t observations = ++state.observations[task];
    const bool inactive = observations >= cfg.min_observations &&
                          (ema <= cfg.lower_success_rate || ema >= cfg.upper_success_rate);
    dynamic_by_task[task] = inactive ? cfg.inactive_weight : 1.0;
    task_dynamic_weights.push_back(dynamic_by_task[task]);
    batch_success_rates.push_back(current_rate);
  }

  const auto opts = advantages.options();
  torch::Tensor static_tensor = torch::tensor(static_weights, torch::kDouble).to(opts);
  std::vector<double> dyn_rows;
  dyn_rows.reserve(rows);
  for (const auto& t : task_ids) dyn_rows.push_back(dynamic_by_task.at(t));
  torch::Tensor dynamic_tensor = torch::tensor(dyn_rows, torch::kDouble).to(opts);
  torch::Tensor effective_weights = static_tensor * dynamic_tensor;
  torch::Tensor w_tok = layout ? layout->expand(effective_weights) : effective_weights.unsqueeze(-1);
  advantages = advantages * w_tok;
  returns = returns * w_tok;

  auto mean_of = [](const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? std::nan("") : s / static_cast<double>(v.size());
  };
  std::vector<double> inactive_flags;
  for (double w : task_dynamic_weights) inactive_flags.push_back(w < 1.0 ? 1.0 : 0.0);

  std::unordered_map<std::string, double> m;
  m["curriculum/base_success_rate_mean"] = mean_of(batch_success_rates);
  m["curriculum/static_weight_mean"] = static_tensor.mean().item<double>();
  m["curriculum/dynamic_weight_mean"] = mean_of(task_dynamic_weights);
  m["curriculum/effective_weight_mean"] = effective_weights.mean().item<double>();
  m["curriculum/inactive_task_fraction"] = mean_of(inactive_flags);
  return m;
}

AdvantageStageResult compute_advantage_stage(const AdvantageStageInputs& in, CurriculumState& state) {
  AdvantageStageResult out;
  // use_kl_in_reward=False: token_level_rewards = token_level_scores (= rm_scores)
  auto r = compute_advantage_for_multi_trajectories(in.rm_scores, in.response_mask, in.uid, in.batch_keys,
                                                    in.norm_adv_by_std_in_grpo, 1e-6, in.process_advantages, in.cu_seqlens);
  out.advantages = r.advantages;
  out.returns = r.returns;
  if (in.process_advantages.has_value()) {
    for (const auto& kv : process_reward_metrics(*in.process_advantages, in.response_mask)) {
      out.metrics[kv.first] = kv.second;
    }
  }
  if (in.curriculum.has_value()) {
    for (const auto& kv : apply_curriculum_advantage_weights(out.advantages, out.returns, in.batch_keys,
                                                              in.curriculum_task_ids, in.curriculum_static_weights,
                                                              in.curriculum_base_reward_scores, *in.curriculum,
                                                              state, in.cu_seqlens)) {
      out.metrics[kv.first] = kv.second;
    }
  }
  return out;
}

}  // namespace verl_grpo_prod
