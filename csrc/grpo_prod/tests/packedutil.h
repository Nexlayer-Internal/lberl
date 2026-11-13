// Helpers to build a padded [B,L] batch and its packed (token stream + cu_seqlens) equivalent.
#pragma once
#include <vector>

#include <torch/torch.h>

namespace pk {

struct Pad {
  torch::Tensor lens;  // [B] valid prefix length of each row (padding beyond it)
  int64_t B, L;
};

// concat of each row's first lens[i] columns -> [T]
inline torch::Tensor pack(const torch::Tensor& padded, const torch::Tensor& lens) {
  const int64_t B = padded.size(0);
  std::vector<torch::Tensor> parts;
  for (int64_t i = 0; i < B; ++i) {
    const int64_t n = lens[i].item<int64_t>();
    if (n > 0) parts.push_back(padded[i].narrow(0, 0, n));
  }
  return parts.empty() ? torch::zeros({0}, padded.options()) : torch::cat(parts);
}
inline torch::Tensor cu_from_lens(const torch::Tensor& lens) {
  return torch::cat({torch::zeros({1}, torch::kLong), lens.to(torch::kLong).cumsum(0)});
}
// inverse of pack: scatter a [T] stream back to a zero-padded [B,L]
inline torch::Tensor unpack(const torch::Tensor& packed, const torch::Tensor& lens, int64_t L) {
  const int64_t B = lens.size(0);
  torch::Tensor out = torch::zeros({B, L}, packed.options());
  int64_t off = 0;
  for (int64_t i = 0; i < B; ++i) {
    const int64_t n = lens[i].item<int64_t>();
    if (n > 0) out[i].narrow(0, 0, n).copy_(packed.narrow(0, off, n));
    off += n;
  }
  return out;
}

}  // namespace pk
