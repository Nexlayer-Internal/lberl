#!/usr/bin/env bash
# Pure-C++ build of grpo_prod + its tests against libtorch ONLY (no torch_python, no pybind11).
# (libtorch is located via the python torch package purely as a convenient install prefix; the
#  produced executables do not load Python.)  CPU only.   Usage: ./build.sh && ./build/run_tests.sh
set -euo pipefail
shopt -s nullglob
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC="$HERE/.."
TORCH_PYTHON="${TORCH_PYTHON:-python3}"
BUILD_DIR="${BUILD_DIR:-$HERE/build}"
TORCH_DIR="$("$TORCH_PYTHON" -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
mkdir -p "$BUILD_DIR/obj"
INC=(-I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" -I"$CSRC/core_algos/include"
     -I"$CSRC/rollout_corr/include" -I"$CSRC/data_proto/include" -I"$HERE/include" -I"$HERE/tests")
FLAGS=(-std=c++17 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1)
SRCS=("$CSRC/core_algos/src/core_algos.cpp" "$CSRC/rollout_corr/src/rollout_corr_helper.cpp"
      "$CSRC/data_proto/src/tensor_batch.cpp" "$HERE"/src/*.cpp)
OBJS=()
for s in "${SRCS[@]}"; do
  o="$BUILD_DIR/obj/$(basename "$s" .cpp).o"; OBJS+=("$o")
  if [ ! -f "$o" ] || [ "$s" -nt "$o" ] || [ -n "$(find "$CSRC" "$HERE/include" -name '*.h' -newer "$o" 2>/dev/null | head -1)" ]; then
    echo "CC $s"; "${CXX:-c++}" "${FLAGS[@]}" "${INC[@]}" -c "$s" -o "$o" &
  fi
done
wait
LIBS=(-L"$TORCH_DIR/lib" -ltorch -ltorch_cpu -lc10 -Wl,-rpath,"$TORCH_DIR/lib")
for t in "$HERE"/tests/test_*.cpp; do
  n="$(basename "$t" .cpp)"; echo "LD $n"
  "${CXX:-c++}" "${FLAGS[@]}" "${INC[@]}" "$t" "${OBJS[@]}" -o "$BUILD_DIR/$n" "${LIBS[@]}"
done
cat > "$BUILD_DIR/run_tests.sh" <<EOT
#!/usr/bin/env bash
set -e
cd "$HERE"
rc=0
for t in "$BUILD_DIR"/test_*; do [ -x "\$t" ] || continue; echo "=== \$(basename \$t)"; CUDA_VISIBLE_DEVICES= "\$t" tests/fixtures || rc=1; done
exit \$rc
EOT
chmod +x "$BUILD_DIR/run_tests.sh"
echo "Built tests in $BUILD_DIR; run: $BUILD_DIR/run_tests.sh"
echo "libtorch-only check: ldd $BUILD_DIR/test_pipeline | grep -i libtorch_python  (expect no output)"
