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
// Packed variable-length layout: one flat token stream [T] plus cu_seqlens [B+1]
// (sequence i owns tokens cu[i]..cu[i+1]); no [bsz, max_resp_len] padding.
// Per-sequence reductions are done per segment with torch's own contiguous
// narrow().sum()/max() kernels (same accuracy class as the padded row reductions,
// differentiable, no giant temporaries). Only B+1 offsets are read on the host.
#pragma once

#include <limits>
#include <vector>

#include <torch/torch.h>

namespace verl_core_algos {

struct SeqLayout {
  std::vector<int64_t> offsets;  // size B+1
  torch::Tensor lengths;         // int64 [B] on the stream's device (for expand)

  static SeqLayout from_cu(const torch::Tensor& cu_seqlens, const torch::Device& device) {
    SeqLayout l;
    torch::Tensor cu = cu_seqlens.to(torch::kCPU).to(torch::kLong).contiguous();
    TORCH_CHECK(cu.dim() == 1 && cu.numel() >= 1, "cu_seqlens must be 1-D with B+1 entries");
    const int64_t* p = cu.data_ptr<int64_t>();
    l.offsets.assign(p, p + cu.numel());
    TORCH_CHECK(l.offsets.front() == 0, "cu_seqlens must start at 0");
    for (size_t i = 1; i < l.offsets.size(); ++i) TORCH_CHECK(l.offsets[i] >= l.offsets[i - 1], "cu_seqlens must be non-decreasing");
    l.lengths = (cu.slice(0, 1) - cu.slice(0, 0, cu.numel() - 1)).to(device);
    return l;
  }
  int64_t num_seqs() const { return static_cast<int64_t>(offsets.size()) - 1; }
  int64_t total() const { return offsets.back(); }

  // [T] -> [B]; empty sequences give 0.
  torch::Tensor seq_sum(const torch::Tensor& v) const {
    TORCH_CHECK(v.dim() == 1 && v.size(0) == total(), "packed stream length ", v.size(0), " != cu_seqlens[-1]=", total());
    std::vector<torch::Tensor> parts;
    parts.reserve(num_seqs());
    // torch.sum promotes bool/int to int64; keep that for empty segments too
    const auto sum_dtype = (v.is_floating_point() || v.is_complex()) ? v.scalar_type() : torch::kLong;
    for (int64_t i = 0; i < num_seqs(); ++i) {
      const int64_t n = offsets[i + 1] - offsets[i];
      parts.push_back(n == 0 ? torch::zeros({}, v.options().dtype(sum_dtype)) : v.narrow(0, offsets[i], n).sum());
    }
    return torch::stack(parts);
  }
  // [T] -> [B]; empty sequences give -inf (callers apply their own all-masked rule).
  torch::Tensor seq_max(const torch::Tensor& v) const {
    std::vector<torch::Tensor> parts;
    parts.reserve(num_seqs());
    for (int64_t i = 0; i < num_seqs(); ++i) {
      const int64_t n = offsets[i + 1] - offsets[i];
      parts.push_back(n == 0 ? torch::full({}, -std::numeric_limits<double>::infinity(), v.options())
                             : v.narrow(0, offsets[i], n).max());
    }
    return torch::stack(parts);
  }
  // [B] -> [T] (each sequence's value repeated over its tokens).
  torch::Tensor expand(const torch::Tensor& per_seq) const {
    return torch::repeat_interleave(per_seq.reshape({-1}), lengths, /*dim=*/0);
  }
};

}  // namespace verl_core_algos
