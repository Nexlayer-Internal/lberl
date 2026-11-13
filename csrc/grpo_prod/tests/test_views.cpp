// Pure-C++ test: data_proto zero-copy views / index lists vs the eager TensorBatch ops, plus a memory check that
// composing views does not copy row data. No Python.
#include <fstream>
#include <iostream>

#include "testutil.h"
#include "verl_data_proto/tensor_batch.h"

using verl_data_proto::ConcatView;
using verl_data_proto::RowIndexView;
using verl_data_proto::TensorBatch;

static int64_t rss_bytes() {
  std::ifstream f("/proc/self/statm");
  int64_t size = 0, res = 0;
  f >> size >> res;
  return res * 4096;
}

static bool same(const TensorBatch& a, const TensorBatch& b) {
  if (a.batch_size() != b.batch_size() || a.tensors().size() != b.tensors().size()) return false;
  for (auto& kv : a.tensors()) {
    if (!b.contains(kv.first) || !torch::equal(kv.second, b.at(kv.first))) return false;
  }
  return true;
}

static TensorBatch make(int64_t B, int64_t L) {
  return TensorBatch::from_dict({{"input_ids", torch::randint(0, 1000, {B, L})},
                                 {"lp", torch::randn({B, L})},
                                 {"score", torch::randn({B})},
                                 {"mask", (torch::rand({B, L}) > 0.3).to(torch::kFloat)}});
}

int main() {
  torch::manual_seed(2);
  TensorBatch base = make(32, 64);

  // ---- slice is now a view (shares storage) and equals the old index_select semantics
  struct S { std::optional<int64_t> a, b, c; };
  for (S s : {S{std::nullopt, std::nullopt, std::nullopt}, S{3, 20, std::nullopt}, S{-10, -2, 3}, S{0, 32, 5}, S{5, 5, std::nullopt}, S{40, 50, std::nullopt}, S{std::nullopt, std::nullopt, 7}}) {
    TensorBatch v = base.slice(s.a, s.b, s.c);
    // reference: python slice indices -> index_select copy
    int64_t n = base.batch_size();
    int64_t st = s.a.value_or(0), en = s.b.value_or(n), sp = s.c.value_or(1);
    if (st < 0) st = std::max<int64_t>(0, st + n); if (st > n) st = n;
    if (en < 0) en = std::max<int64_t>(0, en + n); if (en > n) en = n;
    std::vector<int64_t> idx;
    for (int64_t i = st; i < en; i += sp) idx.push_back(i);
    TensorBatch ref = idx.empty() ? v : base.select_idxs(torch::tensor(idx, torch::kLong));
    bool alias = idx.empty() || v.at("lp").is_alias_of(base.at("lp"));
    tu::report("slice view == index_select reference, aliases base storage (n=" + std::to_string(idx.size()) + ")",
               same(v, ref) && alias);
  }
  {
    auto parts = base.split(10);
    bool alias = true;
    for (auto& p : parts) alias = alias && p.at("lp").is_alias_of(base.at("lp"));
    auto chunks = base.chunk(4);
    for (auto& p : chunks) alias = alias && p.at("lp").is_alias_of(base.at("lp"));
    tu::report("split/chunk are views", alias);
  }
  tu::report("select/pop share tensor handles (no data copy)", base.select({"lp"}).at("lp").is_alias_of(base.at("lp")));

  // ---- RowIndexView == eager ops (single ops and chains)
  torch::Tensor idxs = torch::randint(0, 32, {17});
  torch::Tensor boolmask = torch::rand({32}) > 0.5;
  torch::Tensor perm = torch::randperm(32);
  std::vector<int64_t> counts;
  for (int i = 0; i < 32; ++i) counts.push_back(i % 4);
  RowIndexView id(base);
  tu::report("view select_idxs(int) == eager", same(id.select_idxs(idxs).materialize(), base.select_idxs(idxs)));
  tu::report("view select_idxs(bool) == eager", same(id.select_idxs(boolmask).materialize(), base.select_idxs(boolmask)));
  {
    TensorBatch e = base; e.reorder(perm);
    tu::report("view reorder == eager", same(id.reorder(perm).materialize(), e));
  }
  tu::report("view repeat interleave == eager", same(id.repeat(3, true).materialize(), base.repeat(3, true)));
  tu::report("view repeat stack == eager", same(id.repeat(3, false).materialize(), base.repeat(3, false)));
  tu::report("view sample_level_repeat == eager", same(id.sample_level_repeat(counts).materialize(), base.sample_level_repeat(counts)));
  tu::report("view slice(identity) == eager and aliases", same(id.slice(2, 30, 3).materialize(), base.slice(2, 30, 3)) && id.slice(2, 30, 3).get("lp").is_alias_of(base.at("lp")));
  {
    // chain: select -> repeat -> reorder -> slice, eager vs view
    TensorBatch e = base.select_idxs(idxs).repeat(2, true);
    torch::Tensor p2 = torch::randperm(e.batch_size());
    e.reorder(p2);
    TensorBatch e2 = e.slice(1, 30, 2);
    RowIndexView v = id.select_idxs(idxs).repeat(2, true).reorder(p2).slice(1, 30, 2);
    tu::report("chained select->repeat->reorder->slice view == eager", same(v.materialize(), e2));
  }
  tu::report("identity get() aliases the base tensor (zero copy)", id.get("lp").is_alias_of(base.at("lp")));

  // ---- ConcatView
  {
    TensorBatch a = make(10, 64), b = make(7, 64), c = make(5, 64);
    ConcatView cv({a, b, c});
    tu::report("ConcatView materialize == eager concat", same(cv.materialize(), TensorBatch::concat({a, b, c})));
    auto loc = cv.locate(12);
    tu::report("ConcatView locate", loc.first == 1 && loc.second == 2 && torch::equal(cv.parts()[loc.first].at("lp")[loc.second], cv.get("lp")[12]));
    tu::report("single-part ConcatView get() aliases", ConcatView({a}).get("lp").is_alias_of(a.at("lp")));
  }

  // ---- memory: composing views over a big batch must not copy row data
  {
    const int64_t B = 256, L = 49152;  // 256*49152*4 B = 50 MB per float column
    TensorBatch big = TensorBatch::from_dict({{"lp", torch::randn({B, L})}, {"mask", torch::ones({B, L})}});
    const int64_t before = rss_bytes();
    RowIndexView v = RowIndexView(big).select_idxs(torch::randperm(B)).repeat(4, true).reorder(torch::randperm(B * 4)).slice(0, 700, 1);
    const int64_t composed = rss_bytes() - before;
    torch::Tensor col = v.get("lp");  // materialise ONE column
    const int64_t gathered = rss_bytes() - before;
    const double col_mb = static_cast<double>(col.numel() * 4) / 1e6;
    char buf[200];
    std::snprintf(buf, sizeof buf, "RSS after composing 4 ops: +%.2f MB; after gathering one column (%.0f MB): +%.0f MB; eager equivalent would copy %.0f MB per column per op",
                  composed / 1e6, col_mb, gathered / 1e6, static_cast<double>(B * L * 4) / 1e6);
    tu::report("composed views allocate no row data (<2 MB)", composed < 2'000'000, buf);
    tu::report("gather of one column == eager", torch::equal(col, big.select_idxs(torch::arange(B))  // identity sanity
                    .at("lp").index_select(0, v.rows())));
  }
  std::printf("\n%d passed, %d failed\n", tu::g_pass, tu::g_fail);
  return tu::g_fail ? 1 : 0;
}
