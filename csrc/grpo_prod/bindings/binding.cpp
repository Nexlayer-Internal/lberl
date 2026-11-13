// Validation-only pybind11 glue for the grpo_prod C++ port. Production code
// does NOT use this: the C++ pipeline is exercised without Python by
// tests/test_pipeline.cpp (links libtorch only).
#include <torch/extension.h>

#include <pybind11/stl.h>

#include "verl_core_algos/core_algos.h"
#include "verl_rollout_corr/rollout_corr_helper.h"

namespace py = pybind11;
namespace rc = verl_rollout_corr;

namespace {

rc::ThresholdSpec to_spec(const py::object& o) {
  if (py::isinstance<py::str>(o)) return rc::ThresholdSpec(o.cast<std::string>());
  return rc::ThresholdSpec(o.cast<double>());
}
std::optional<rc::ThresholdSpec> to_opt_spec(const py::object& o) {
  if (o.is_none()) return std::nullopt;
  return to_spec(o);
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
}
