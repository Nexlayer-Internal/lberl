// Validation-only pybind11 glue for the grpo_prod C++ port. Production code
// does NOT use this: the C++ pipeline is exercised without Python by
// tests/test_pipeline.cpp (links libtorch only).
#include <torch/extension.h>

#include <pybind11/stl.h>

#include "verl_core_algos/core_algos.h"
#include "verl_data_proto/tensor_batch.h"
#include "verl_grpo_prod/advantage.h"
#include "verl_grpo_prod/analytic_grad.h"
#include "verl_grpo_prod/bypass_mode.h"
#include "verl_rollout_corr/rollout_corr_helper.h"

namespace py = pybind11;
namespace rc = verl_rollout_corr;
namespace ca = verl_core_algos;
namespace gp = verl_grpo_prod;

namespace {

rc::ThresholdSpec to_spec(const py::object& o) {
  if (py::isinstance<py::str>(o)) return rc::ThresholdSpec(o.cast<std::string>());
  return rc::ThresholdSpec(o.cast<double>());
}
std::optional<rc::ThresholdSpec> to_opt_spec(const py::object& o) {
  if (o.is_none()) return std::nullopt;
  return to_spec(o);
}


ca::PolicyLossConfig make_cfg(double clip_ratio, std::optional<double> lo, std::optional<double> hi, double clip_c,
                              const std::string& agg_mode, int64_t dp_size, std::optional<double> batch_num_tokens,
                              std::optional<double> global_batch_size, std::optional<double> loss_scale_factor) {
  ca::PolicyLossConfig c;
  c.clip_ratio = clip_ratio;
  c.clip_ratio_low = lo;
  c.clip_ratio_high = hi;
  c.clip_ratio_c = clip_c;
  c.loss_agg_mode = ca::parse_loss_agg_mode(agg_mode);
  c.agg_opts.dp_size = dp_size;
  c.agg_opts.batch_num_tokens = batch_num_tokens;
  c.agg_opts.global_batch_size = global_batch_size;
  c.agg_opts.loss_scale_factor = loss_scale_factor;
  return c;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "compute_rollout_correction_and_rejection_mask",
      [](const torch::Tensor& old_log_prob, const torch::Tensor& rollout_log_prob, const torch::Tensor& response_mask,
         std::optional<std::string> rollout_is, py::object rollout_is_threshold, bool rollout_is_batch_normalize,
         std::optional<std::string> rollout_rs, py::object rollout_rs_threshold) {
        auto r = rc::compute_rollout_correction_and_rejection_mask(
            old_log_prob, rollout_log_prob, response_mask, rollout_is, to_opt_spec(rollout_is_threshold),
            rollout_is_batch_normalize, rollout_rs, to_opt_spec(rollout_rs_threshold));
        return std::make_tuple(r.rollout_is_weights, r.modified_response_mask, r.metrics);
      },
      py::arg("old_log_prob"), py::arg("rollout_log_prob"), py::arg("response_mask"),
      py::arg("rollout_is") = py::none(), py::arg("rollout_is_threshold") = 2.0,
      py::arg("rollout_is_batch_normalize") = false, py::arg("rollout_rs") = py::none(),
      py::arg("rollout_rs_threshold") = py::none());
  m.def("compute_compact_offpolicy_metrics", &rc::compute_compact_offpolicy_metrics, py::arg("old_log_prob"),
        py::arg("rollout_log_prob"), py::arg("response_mask"), py::arg("prefix") = "rollout_corr/");
  m.def("compute_detailed_offpolicy_metrics", &rc::compute_detailed_offpolicy_metrics, py::arg("old_log_prob"),
        py::arg("rollout_log_prob"), py::arg("response_mask"), py::arg("total_response_lengths") = py::none(),
        py::arg("prefix") = "rollout_corr/");

  m.def(
      "compute_policy_loss_vanilla",
      [](const torch::Tensor& old_lp, const torch::Tensor& lp, const torch::Tensor& adv, const torch::Tensor& mask,
         const std::string& agg_mode, double clip_ratio, std::optional<double> lo, std::optional<double> hi,
         double clip_c, int64_t dp_size, std::optional<double> bnt, std::optional<double> gbs,
         std::optional<double> lsf, std::optional<torch::Tensor> is_w) {
        auto r = ca::compute_policy_loss_vanilla(old_lp, lp, adv, mask,
                                                 make_cfg(clip_ratio, lo, hi, clip_c, agg_mode, dp_size, bnt, gbs, lsf),
                                                 is_w);
        std::unordered_map<std::string, double> met{{"actor/pg_clipfrac", r.pg_clipfrac},
                                                    {"actor/ppo_kl", r.ppo_kl},
                                                    {"actor/pg_clipfrac_lower", r.pg_clipfrac_lower}};
        return std::make_tuple(r.pg_loss, met);
      },
      py::arg("old_log_prob"), py::arg("log_prob"), py::arg("advantages"), py::arg("response_mask"),
      py::arg("loss_agg_mode") = "token-mean", py::arg("clip_ratio") = 0.2, py::arg("clip_ratio_low") = py::none(),
      py::arg("clip_ratio_high") = py::none(), py::arg("clip_ratio_c") = 3.0, py::arg("dp_size") = 1,
      py::arg("batch_num_tokens") = py::none(), py::arg("global_batch_size") = py::none(),
      py::arg("loss_scale_factor") = py::none(), py::arg("rollout_is_weights") = py::none());
  m.def(
      "compute_policy_loss_reinforce",
      [](const torch::Tensor& rollout_lp, const torch::Tensor& lp, const torch::Tensor& adv, const torch::Tensor& mask,
         const std::string& agg_mode, int64_t dp_size, std::optional<double> bnt, std::optional<double> gbs,
         std::optional<double> lsf, std::optional<torch::Tensor> is_w) {
        ca::AggLossOptions o;
        o.dp_size = dp_size; o.batch_num_tokens = bnt; o.global_batch_size = gbs; o.loss_scale_factor = lsf;
        auto r = ca::compute_policy_loss_reinforce(rollout_lp, lp, adv, mask, ca::parse_loss_agg_mode(agg_mode), o, is_w);
        std::unordered_map<std::string, double> met{{"actor/ppo_kl", r.ppo_kl}};
        return std::make_tuple(r.pg_loss, met);
      },
      py::arg("rollout_log_prob"), py::arg("log_prob"), py::arg("advantages"), py::arg("response_mask"),
      py::arg("loss_agg_mode") = "token-mean", py::arg("dp_size") = 1, py::arg("batch_num_tokens") = py::none(),
      py::arg("global_batch_size") = py::none(), py::arg("loss_scale_factor") = py::none(),
      py::arg("rollout_is_weights") = py::none());
  m.def(
      "compute_policy_loss_bypass_mode",
      [](const torch::Tensor& old_lp, const torch::Tensor& lp, const torch::Tensor& adv, const torch::Tensor& mask,
         const std::string& agg_mode, double clip_ratio, std::optional<double> lo, std::optional<double> hi,
         double clip_c, int64_t dp_size, std::optional<double> bnt, std::optional<double> gbs,
         std::optional<double> lsf, const std::string& loss_type, std::optional<std::string> rollout_is,
         py::object rollout_is_threshold, bool rollout_is_batch_normalize, std::optional<std::string> rollout_rs,
         py::object rollout_rs_threshold) {
        gp::RolloutCorrectionConfig rcfg;
        rcfg.loss_type = loss_type;
        rcfg.rollout_is = rollout_is;
        rcfg.rollout_is_threshold = to_opt_spec(rollout_is_threshold);
        rcfg.rollout_is_batch_normalize = rollout_is_batch_normalize;
        rcfg.rollout_rs = rollout_rs;
        rcfg.rollout_rs_threshold = to_opt_spec(rollout_rs_threshold);
        auto r = gp::compute_policy_loss_bypass_mode(
            old_lp, lp, adv, mask, make_cfg(clip_ratio, lo, hi, clip_c, agg_mode, dp_size, bnt, gbs, lsf), rcfg);
        return std::make_tuple(r.pg_loss, r.metrics);
      },
      py::arg("old_log_prob"), py::arg("log_prob"), py::arg("advantages"), py::arg("response_mask"),
      py::arg("loss_agg_mode") = "token-mean", py::arg("clip_ratio") = 0.2, py::arg("clip_ratio_low") = py::none(),
      py::arg("clip_ratio_high") = py::none(), py::arg("clip_ratio_c") = 3.0, py::arg("dp_size") = 1,
      py::arg("batch_num_tokens") = py::none(), py::arg("global_batch_size") = py::none(),
      py::arg("loss_scale_factor") = py::none(), py::arg("loss_type") = "ppo_clip",
      py::arg("rollout_is") = py::none(), py::arg("rollout_is_threshold") = 2.0,
      py::arg("rollout_is_batch_normalize") = false, py::arg("rollout_rs") = py::none(),
      py::arg("rollout_rs_threshold") = py::none());

  // ---- advantage path ----
  m.def(
      "compute_grpo_outcome_advantage_uid",
      [](const torch::Tensor& rewards, const torch::Tensor& mask, const std::vector<std::string>& uid, double eps,
         bool norm) {
        auto r = gp::compute_grpo_outcome_advantage_uid(rewards, mask, uid, eps, norm);
        return std::make_tuple(r.first, r.second);
      },
      py::arg("token_level_rewards"), py::arg("response_mask"), py::arg("uid"), py::arg("epsilon") = 1e-6,
      py::arg("norm_adv_by_std_in_grpo") = true);
  m.def(
      "compute_advantage_for_multi_trajectories",
      [](const torch::Tensor& rewards, const torch::Tensor& mask, const std::vector<std::string>& uid,
         const std::vector<std::string>& keys, bool norm, std::optional<torch::Tensor> process_adv) {
        auto r = gp::compute_advantage_for_multi_trajectories(rewards, mask, uid, keys, norm, 1e-6, process_adv);
        return std::make_tuple(r.advantages, r.returns);
      },
      py::arg("token_level_rewards"), py::arg("response_mask"), py::arg("uid"), py::arg("batch_keys"),
      py::arg("norm_adv_by_std_in_grpo") = true, py::arg("process_advantages") = py::none());
  m.def("process_reward_metrics", &gp::process_reward_metrics, py::arg("process_advantages"),
        py::arg("response_mask"));

  py::class_<gp::CurriculumState>(m, "CurriculumState")
      .def(py::init<>())
      .def_readwrite("success_ema", &gp::CurriculumState::success_ema)
      .def_readwrite("observations", &gp::CurriculumState::observations);
  py::class_<gp::CurriculumConfig>(m, "CurriculumConfig")
      .def(py::init<>())
      .def_readwrite("ema_decay", &gp::CurriculumConfig::ema_decay)
      .def_readwrite("min_observations", &gp::CurriculumConfig::min_observations)
      .def_readwrite("lower_success_rate", &gp::CurriculumConfig::lower_success_rate)
      .def_readwrite("upper_success_rate", &gp::CurriculumConfig::upper_success_rate)
      .def_readwrite("inactive_weight", &gp::CurriculumConfig::inactive_weight);
  m.def(
      "apply_curriculum_advantage_weights",
      [](torch::Tensor advantages, torch::Tensor returns, const std::vector<std::string>& keys,
         const std::vector<std::string>& task_ids, const std::vector<double>& sw, const std::vector<double>& base,
         const gp::CurriculumConfig& cfg, gp::CurriculumState& state) {
        auto met = gp::apply_curriculum_advantage_weights(advantages, returns, keys, task_ids, sw, base, cfg, state);
        return std::make_tuple(advantages, returns, met);
      },
      py::arg("advantages"), py::arg("returns"), py::arg("batch_keys"), py::arg("task_ids"),
      py::arg("static_weights"), py::arg("base_reward_scores"), py::arg("config"), py::arg("state"));
  m.def(
      "compute_advantage_stage",
      [](const torch::Tensor& rm_scores, const torch::Tensor& mask, const std::vector<std::string>& uid,
         const std::vector<std::string>& keys, std::optional<torch::Tensor> process_adv, bool norm,
         std::optional<gp::CurriculumConfig> cur, const std::vector<std::string>& task_ids,
         const std::vector<double>& sw, const std::vector<double>& base, gp::CurriculumState& state) {
        gp::AdvantageStageInputs in;
        in.rm_scores = rm_scores; in.response_mask = mask; in.uid = uid; in.batch_keys = keys;
        in.process_advantages = process_adv; in.norm_adv_by_std_in_grpo = norm; in.curriculum = cur;
        in.curriculum_task_ids = task_ids; in.curriculum_static_weights = sw; in.curriculum_base_reward_scores = base;
        auto r = gp::compute_advantage_stage(in, state);
        return std::make_tuple(r.advantages, r.returns, r.metrics);
      },
      py::arg("rm_scores"), py::arg("response_mask"), py::arg("uid"), py::arg("batch_keys"),
      py::arg("process_advantages") = py::none(), py::arg("norm_adv_by_std_in_grpo") = true,
      py::arg("curriculum") = py::none(), py::arg("curriculum_task_ids") = std::vector<std::string>{},
      py::arg("curriculum_static_weights") = std::vector<double>{},
      py::arg("curriculum_base_reward_scores") = std::vector<double>{}, py::arg("state"));

  // ---- batch-level bypass helpers (dict[str, Tensor] <-> TensorBatch) ----
  m.def(
      "apply_bypass_mode",
      [](std::unordered_map<std::string, torch::Tensor> tensors) {
        auto b = verl_data_proto::TensorBatch::from_dict(tensors);
        auto setup = gp::apply_bypass_mode(b, gp::RolloutCorrectionConfig{});
        return std::make_tuple(b.tensors(), setup.loss_mode);
      },
      py::arg("batch"));
  m.def(
      "compute_rollout_correction_and_add_to_batch",
      [](std::unordered_map<std::string, torch::Tensor> tensors, std::optional<std::string> rollout_is,
         py::object rollout_is_threshold, bool bn, std::optional<std::string> rollout_rs, py::object rs_threshold) {
        auto b = verl_data_proto::TensorBatch::from_dict(tensors);
        gp::RolloutCorrectionConfig c;
        c.rollout_is = rollout_is; c.rollout_is_threshold = to_opt_spec(rollout_is_threshold);
        c.rollout_is_batch_normalize = bn; c.rollout_rs = rollout_rs; c.rollout_rs_threshold = to_opt_spec(rs_threshold);
        auto met = gp::compute_rollout_correction_and_add_to_batch(b, c);
        return std::make_tuple(b.tensors(), met);
      },
      py::arg("batch"), py::arg("rollout_is") = py::none(), py::arg("rollout_is_threshold") = 2.0,
      py::arg("rollout_is_batch_normalize") = false, py::arg("rollout_rs") = py::none(),
      py::arg("rollout_rs_threshold") = py::none());

  // ---- analytic gradients ----
  m.def(
      "policy_loss_vanilla_grad",
      [](const torch::Tensor& old_lp, const torch::Tensor& lp, const torch::Tensor& adv, const torch::Tensor& mask,
         const std::string& agg_mode, double clip_ratio, std::optional<double> lo, std::optional<double> hi,
         double clip_c, int64_t dp_size, std::optional<double> bnt, std::optional<double> gbs,
         std::optional<double> lsf, std::optional<torch::Tensor> is_w) {
        return gp::policy_loss_vanilla_grad(old_lp, lp, adv, mask,
                                            make_cfg(clip_ratio, lo, hi, clip_c, agg_mode, dp_size, bnt, gbs, lsf), is_w);
      },
      py::arg("old_log_prob"), py::arg("log_prob"), py::arg("advantages"), py::arg("response_mask"),
      py::arg("loss_agg_mode") = "token-mean", py::arg("clip_ratio") = 0.2, py::arg("clip_ratio_low") = py::none(),
      py::arg("clip_ratio_high") = py::none(), py::arg("clip_ratio_c") = 3.0, py::arg("dp_size") = 1,
      py::arg("batch_num_tokens") = py::none(), py::arg("global_batch_size") = py::none(),
      py::arg("loss_scale_factor") = py::none(), py::arg("rollout_is_weights") = py::none());
  m.def(
      "policy_loss_reinforce_grad",
      [](const torch::Tensor& adv, const torch::Tensor& mask, const std::string& agg_mode, int64_t dp_size,
         std::optional<double> bnt, std::optional<double> gbs, std::optional<double> lsf,
         std::optional<torch::Tensor> is_w) {
        ca::AggLossOptions o;
        o.dp_size = dp_size; o.batch_num_tokens = bnt; o.global_batch_size = gbs; o.loss_scale_factor = lsf;
        return gp::policy_loss_reinforce_grad(adv, mask, ca::parse_loss_agg_mode(agg_mode), o, is_w);
      },
      py::arg("advantages"), py::arg("response_mask"), py::arg("loss_agg_mode") = "token-mean",
      py::arg("dp_size") = 1, py::arg("batch_num_tokens") = py::none(), py::arg("global_batch_size") = py::none(),
      py::arg("loss_scale_factor") = py::none(), py::arg("rollout_is_weights") = py::none());
  m.def(
      "policy_loss_bypass_mode_grad",
      [](const torch::Tensor& old_lp, const torch::Tensor& lp, const torch::Tensor& adv, const torch::Tensor& mask,
         const std::string& agg_mode, double clip_ratio, std::optional<double> lo, std::optional<double> hi,
         double clip_c, const std::string& loss_type, std::optional<std::string> rollout_is,
         py::object rollout_is_threshold, bool bn, std::optional<std::string> rollout_rs, py::object rs_threshold) {
        gp::RolloutCorrectionConfig rcfg;
        rcfg.loss_type = loss_type; rcfg.rollout_is = rollout_is; rcfg.rollout_is_threshold = to_opt_spec(rollout_is_threshold);
        rcfg.rollout_is_batch_normalize = bn; rcfg.rollout_rs = rollout_rs; rcfg.rollout_rs_threshold = to_opt_spec(rs_threshold);
        return gp::policy_loss_bypass_mode_grad(old_lp, lp, adv, mask,
                                                make_cfg(clip_ratio, lo, hi, clip_c, agg_mode, 1, std::nullopt, std::nullopt, std::nullopt), rcfg);
      },
      py::arg("old_log_prob"), py::arg("log_prob"), py::arg("advantages"), py::arg("response_mask"),
      py::arg("loss_agg_mode") = "token-mean", py::arg("clip_ratio") = 0.2, py::arg("clip_ratio_low") = py::none(),
      py::arg("clip_ratio_high") = py::none(), py::arg("clip_ratio_c") = 3.0, py::arg("loss_type") = "ppo_clip",
      py::arg("rollout_is") = py::none(), py::arg("rollout_is_threshold") = 2.0,
      py::arg("rollout_is_batch_normalize") = false, py::arg("rollout_rs") = py::none(),
      py::arg("rollout_rs_threshold") = py::none());
  m.def(
      "kl_loss_grad",
      [](const torch::Tensor& lp, const torch::Tensor& ref, const torch::Tensor& mask, const std::string& kind,
         const std::string& agg_mode, double coef) {
        return gp::kl_loss_grad(lp, ref, mask, kind, ca::parse_loss_agg_mode(agg_mode), ca::AggLossOptions{}, coef);
      },
      py::arg("log_prob"), py::arg("ref_log_prob"), py::arg("response_mask"), py::arg("kl_penalty_kind"),
      py::arg("loss_agg_mode") = "token-mean", py::arg("coef") = 1.0);
}
