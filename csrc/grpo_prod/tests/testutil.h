// Minimal helpers shared by the pure-C++ tests (libtorch only, no Python).
#pragma once
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <torch/torch.h>

namespace tu {

inline int g_fail = 0, g_pass = 0;

inline void report(const std::string& tag, bool ok, const std::string& detail = "") {
  (ok ? g_pass : g_fail)++;
  std::printf("[%s] %s %s\n", ok ? "PASS" : "FAIL", tag.c_str(), detail.c_str());
}

inline double rel(double a, double b) {
  const double d = std::fabs(a - b);
  return std::fabs(b) > 1e-12 ? d / std::fabs(b) : d;
}

struct ErrStat {
  double max_abs = 0, max_rel = 0, ref_max = 0;
};
// max abs err, and max rel err over elements with |ref| > 1e-3*max|ref|.
inline ErrStat tensor_err(const torch::Tensor& a, const torch::Tensor& ref) {
  torch::Tensor ad = a.to(torch::kDouble), rd = ref.to(torch::kDouble);
  torch::Tensor d = (ad - rd).abs();
  ErrStat e;
  if (d.numel() == 0) return e;
  e.max_abs = d.max().item<double>();
  e.ref_max = rd.abs().max().item<double>();
  torch::Tensor sig = rd.abs() > 1e-3 * std::max(e.ref_max, 1e-30);
  if (sig.any().item<bool>()) {
    e.max_rel = (d / rd.abs().clamp_min(1e-30)).index({sig}).max().item<double>();
  }
  return e;
}
inline bool within(const ErrStat& e, double tol) { return e.max_abs <= tol * std::max(e.ref_max, 1e-12) + 1e-12 && e.max_rel <= tol; }

// ---- fixture reader: lines "T name f|i ndim dims..." + values, "S", "D", "M", "C" ----
struct Fixture {
  std::map<std::string, torch::Tensor> t;
  std::map<std::string, std::vector<std::string>> s;
  std::map<std::string, std::vector<double>> d;
  std::map<std::string, std::map<std::string, double>> m;
  std::map<std::string, std::string> c;
};

inline Fixture read_fixture(const std::string& path) {
  std::ifstream in(path);
  TORCH_CHECK(in.good(), "cannot open fixture ", path);
  Fixture f;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream h(line);
    std::string kind, name;
    h >> kind >> name;
    if (kind == "C") {
      std::string v;
      std::getline(h, v);
      f.c[name] = v.empty() ? v : v.substr(1);
    } else if (kind == "T") {
      std::string dt;
      int64_t nd;
      h >> dt >> nd;
      std::vector<int64_t> dims(nd);
      int64_t n = 1;
      for (auto& x : dims) { h >> x; n *= x; }
      std::getline(in, line);
      std::istringstream vs(line);
      if (dt == "f") {
        std::vector<double> v(n);
        for (auto& x : v) vs >> x;
        f.t[name] = torch::tensor(v, torch::kDouble).to(torch::kFloat).reshape(dims);
      } else {
        std::vector<int64_t> v(n);
        for (auto& x : v) vs >> x;
        f.t[name] = torch::tensor(v, torch::kLong).reshape(dims);
      }
    } else if (kind == "S") {
      int64_t n;
      h >> n;
      std::vector<std::string> v(n);
      for (auto& x : v) std::getline(in, x);
      f.s[name] = v;
    } else if (kind == "D") {
      int64_t n;
      h >> n;
      std::getline(in, line);
      std::istringstream vs(line);
      std::vector<double> v(n);
      for (auto& x : v) vs >> x;
      f.d[name] = v;
    } else if (kind == "M") {
      int64_t n;
      h >> n;
      for (int64_t i = 0; i < n; ++i) {
        std::getline(in, line);
        std::istringstream ls(line);
        std::string k;
        double v;
        ls >> k >> v;
        f.m[name][k] = v;
      }
    }
  }
  return f;
}

}  // namespace tu
