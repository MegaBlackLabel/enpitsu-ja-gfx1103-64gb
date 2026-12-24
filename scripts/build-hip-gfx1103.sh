#!/usr/bin/env bash
# Build the gfx1103-optimized llama.cpp fork (AaronWangTT/llama.cpp, Qwen4-35B-A3B branch)
# with an isolated ROCm/HIP toolchain extracted from Arch/Omarchy packages.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK_DIR:-$ROOT/.build-gfx1103}"
FORK="${FORK:-AaronWangTT/llama.cpp}"
REV="${REV:-f848e73896b659e64512456e1f3f0a36f0790690}"
JOBS="${JOBS:-8}"

SRC="$WORK/src"
SDK="$WORK/sdk"
ROCM="$SDK/opt/rocm"
BUILD="$WORK/build"
LOGS="$WORK/logs"

for cmd in pacman cmake curl bsdtar sha256sum ninja; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "missing: $cmd" >&2; exit 1; }
done

mkdir -p "$WORK" "$LOGS" "$SRC" "$SDK"

echo "[1/4] Fetching $FORK @ $REV"
if [[ ! -f "$SRC/CMakeLists.txt" ]]; then
  archive="$WORK/fork.tar.gz"
  curl -fL --retry 5 --retry-delay 3 -o "$archive" \
    "https://github.com/${FORK}/archive/${REV}.tar.gz"
  tar -xzf "$archive" --strip-components=1 -C "$SRC"
fi

echo "[2/4] Extracting isolated ROCm/HIP packages into $SDK"
# These are the packages used for the verified build. pacman resolves their dependencies.
PKGS=(
  hipblas rocblas hip-runtime-amd rocm-llvm ninja rocm-device-libs
  rocm-core hsa-rocr rocprofiler-register rocminfo
)
mapfile -t PKG_FILES < <(pacman -Sp --print-format '%f' "${PKGS[@]}")
sudo pacman -Sw --noconfirm --noprogressbar "${PKGS[@]}"
for pkg in "${PKG_FILES[@]}"; do
  cache="/var/cache/pacman/pkg/$pkg"
  if [[ ! -f "$cache" ]]; then
    echo "package not found in cache: $cache" >&2
    exit 1
  fi
  bsdtar --exclude '.BUILDINFO' --exclude '.PKGINFO' --exclude '.MTREE' --exclude '.INSTALL' \
    -xf "$cache" -C "$SDK"
done

# The extracted tree still contains absolute symlinks into /opt/rocm; point them into our SDK.
while IFS= read -r link; do
  target="$(readlink "$link" || true)"
  if [[ "$target" == /opt/rocm/* ]]; then
    ln -sfn "$SDK$target" "$link"
  fi
done < <(find "$ROCM/llvm" "$ROCM/bin" -maxdepth 1 -type l \( -name 'amdclang*' -o -name 'amdlld' -o -name 'llvm' \) 2>/dev/null)

export ROCM_PATH="$ROCM"
export HIP_PATH="$ROCM"
export HIP_CLANG_PATH="$ROCM/lib/llvm/bin"
export HIP_DEVICE_LIB_PATH="$ROCM/amdgcn/bitcode"
export HIP_PLATFORM=amd
export HIPCXX="$ROCM/lib/llvm/bin/clang++"
export ROCBLAS_TENSILE_LIBPATH="$ROCM/lib/rocblas/library"
export HIP_LIBS="$ROCM/lib:$ROCM/lib/llvm/lib:$SDK/usr/lib"
export LD_LIBRARY_PATH="$HIP_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$SDK/usr/bin:$ROCM/bin:$ROCM/lib/llvm/bin:$PATH"

echo "[3/4] Configuring gfx1103 HIP build"
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_PREFIX_PATH="$ROCM;$SDK/usr" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM" \
  -DCMAKE_BUILD_RPATH="${HIP_LIBS//:/;}" \
  -DGGML_HIP=ON \
  -DGGML_NATIVE=ON \
  -DGPU_TARGETS=gfx1103 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1103 \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DGGML_HIP_NO_VOPD=ON \
  -DLLAMA_BUILD_COMMIT="${REV:0:8}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DLLAMA_SUBPROCESS=ON \
  -DMTMD_VIDEO=ON \
  2>&1 | tee "$LOGS/configure.log"

echo "[4/4] Building llama-server, llama-bench, llama-mtp-graft"
cmake --build "$BUILD" --parallel "$JOBS" \
  --target llama-mtp-graft llama-bench llama-server \
  2>&1 | tee "$LOGS/build.log"

"$BUILD/bin/llama-server" --list-devices
echo "Built: $BUILD/bin/llama-server"
