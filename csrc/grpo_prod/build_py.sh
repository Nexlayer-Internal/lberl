#!/usr/bin/env bash
# Builds the validation-only pybind11 module `lberl_prod_py` (links torch_python;
# NOT used by the pure-C++ test, which links libtorch only). CPU use only.
set -euo pipefail
shopt -s nullglob
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC="$HERE/.."
PY="${TORCH_PYTHON:-python3}"
BUILD_DIR="${BUILD_DIR:-$HERE/build}"
TORCH_DIR="$("$PY" -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
PYINC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
EXT="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
mkdir -p "$BUILD_DIR"
SRCS=("$CSRC/core_algos/src/core_algos.cpp" "$CSRC/rollout_corr/src/rollout_corr_helper.cpp"
      "$CSRC/data_proto/src/tensor_batch.cpp" "$HERE"/src/*.cpp "$HERE/bindings/binding.cpp")
g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_EXTENSION_NAME=lberl_prod_py -DTORCH_API_INCLUDE_EXTENSION_H \
  -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" -I"$PYINC" \
  -I"$CSRC/core_algos/include" -I"$CSRC/rollout_corr/include" -I"$CSRC/data_proto/include" -I"$HERE/include" \
  "${SRCS[@]}" -o "$BUILD_DIR/lberl_prod_py$EXT" \
  -L"$TORCH_DIR/lib" -ltorch -ltorch_cpu -lc10 -ltorch_python -Wl,-rpath,"$TORCH_DIR/lib"
echo "Built: $BUILD_DIR/lberl_prod_py$EXT"
