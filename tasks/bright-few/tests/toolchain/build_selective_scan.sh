#!/bin/sh
# Build and install the selective_scan CUDA kernels of VMamba / ChangeMamba (the modules
# selective_scan_cuda_core, _oflex and _ndstate) from ChangeMamba's kernels/selective_scan.
#
#     sh build_selective_scan.sh <source dir>        (as root, during the image build)
#
# The source as published does not build with this image's toolchain; three things change:
#   1. CUDA 13 cannot target sm_70 any more: build for sm_80, sm_90 and sm_100, plus
#      compute_100 PTX.
#   2. torch 2.14's headers require C++20, the source asks for C++17.
#   3. CCCL 3 (CUDA 13) removed cub::LaneId() and cub::CTA_SYNC(): use (threadIdx.x % 32) and
#      __syncthreads(), which is what they were (the kernels use one-dimensional blocks).
set -eu
src=${1:?selective_scan source directory}
: "${CUDA_HOME:?CUDA_HOME must point at the pip-installed CUDA toolkit}"
test -x "$CUDA_HOME/bin/nvcc"
"$CUDA_HOME/bin/nvcc" --version | tail -2

# torch.utils.cpp_extension links -lcudart from $CUDA_HOME/lib64; the pip toolkit keeps its
# libraries in lib/ and ships only the versioned libcudart.so.13.
mkdir -p "$CUDA_HOME/lib64"
for f in "$CUDA_HOME"/lib/*; do ln -sf "$f" "$CUDA_HOME/lib64/"; done
ln -sf "$CUDA_HOME/lib/libcudart.so.13" "$CUDA_HOME/lib64/libcudart.so"

cd "$src"
python3 - <<'EOF'
import re
p = "setup.py"
s = open(p).read()
old = re.search(r'    cc_flag.append\("-gencode"\)\n    cc_flag.append\("arch=compute_70,code=sm_70"\).*?(?=    # HACK)', s, flags=re.S)
assert old, "setup.py: the -gencode block was not found"
s = s.replace(old.group(0), '    cc_flag += ["-gencode", "arch=compute_80,code=sm_80", '
                            '"-gencode", "arch=compute_90,code=sm_90", '
                            '"-gencode", "arch=compute_100,code=sm_100", '
                            '"-gencode", "arch=compute_100,code=compute_100"]\n\n')
assert s.count('"-std=c++17"') == 2, "setup.py: expected two -std=c++17"
s = s.replace('"-std=c++17"', '"-std=c++20"')
open(p, "w").write(s)
EOF
sed -i 's/cub::LaneId()/(threadIdx.x % 32)/g; s/cub::CTA_SYNC()/__syncthreads()/g' csrc/selective_scan/reverse_scan.cuh
if grep -rn "cub::LaneId\|cub::CTA_SYNC" csrc; then echo "CCCL 2 calls left" >&2; exit 1; fi

if ! MAX_JOBS=${MAX_JOBS:-32} pip install --no-build-isolation --no-deps -v . > /tmp/selective_scan_build.log 2>&1; then
    tail -60 /tmp/selective_scan_build.log >&2; exit 1
fi
tail -3 /tmp/selective_scan_build.log; rm -f /tmp/selective_scan_build.log
python3 -c "import torch, selective_scan_cuda_core, selective_scan_cuda_oflex, selective_scan_cuda_ndstate; print('selective_scan ok')"
