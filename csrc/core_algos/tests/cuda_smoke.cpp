#include <verl_core_algos/core_algos.h>
#include <torch/torch.h>
#include <iostream>

int main() {
  TORCH_CHECK(torch::cuda::is_available(), "CUDA not available");
  auto device = torch::kCUDA;
  int64_t bsz = 8, resp_len = 16;
  auto token_level_rewards = torch::randn({bsz, resp_len}, device);
  auto response_mask = torch::ones({bsz, resp_len}, device);
  std::vector<int64_t> index;
  for (int64_t i = 0; i < bsz; i++) index.push_back(i / 2); // groups of 2

  auto result = verl_core_algos::compute_grpo_outcome_advantage(
      token_level_rewards, response_mask, index, 1e-6, true);
  TORCH_CHECK(result.advantages.is_cuda(), "advantage output is not on CUDA");
  TORCH_CHECK(result.returns.is_cuda(), "returns output is not on CUDA");
  TORCH_CHECK(!torch::any(torch::isnan(result.advantages)).item<bool>(), "NaN in CUDA advantage output");
  std::cout << "CUDA smoke test PASSED: advantage/returns computed on device=" << result.advantages.device()
            << ", no NaNs, shape=" << result.advantages.sizes() << std::endl;
  return 0;
}
