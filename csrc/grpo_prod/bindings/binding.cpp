// Validation-only pybind11 glue for the grpo_prod C++ port. Production code
// does NOT use this: the C++ pipeline is exercised without Python by
// tests/test_pipeline.cpp (links libtorch only).
#include <torch/extension.h>

#include <pybind11/stl.h>

#include "verl_core_algos/core_algos.h"
#include "verl_data_proto/tensor_batch.h"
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
}
