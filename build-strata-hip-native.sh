#!/usr/bin/env bash
# build-strata-hip-native.sh - every Strata program that runs on AMD (HIP / ROCm) on Linux, tuned for THIS machine only.
#
#   ./build-strata-hip-native.sh                                   # everything, for the first GPU rocminfo finds
#   TARGETS="flash_next vision" ./build-strata-hip-native.sh       # only some of them
#   ARCH=gfx1031 ./build-strata-hip-native.sh                      # or name the GPU arch(s): "gfx1031;gfx1100"
#
# TARGETS (all by default):
#   flash_next  `strata`, the Strata engine at its default model shape (Qwen3.8-Flash-Next / Qwen3.6-35B-A3B)  -> $OUT/engine-flash_next/strata
#   q4_lite     `strata` at -DSTRATA_GEOMETRY=q4_lite and the standalone `strata-q4-lite` (Qwen4-35B-A3B)
#                                                               -> $OUT/engine-q4_lite/strata, $OUT/q4lite/strata-q4-lite
#   inkling     `strata-inkling` (Inkling-2-Mini)                                  -> $OUT/engine-flash_next/src/inkling2/strata-inkling
#   hy4         `strata-hy4` (Hy4-Flash)                                           -> $OUT/engine-flash_next/strata-hy4
#   vision      the picture readers `strata-vision` (CPU) and `strata-vision-hip` (GPU)  -> $OUT/vision-cpu/bin, $OUT/vision-hip/bin
# Not built: strata-ling32 (NVIDIA only), strata-split (2-4 cards), the q4_mid / q4_big / q4_deep shapes (no model of theirs is offered).
# install-strata-hip-native.sh makes them the engines `strata launch` and the app start.
#
# What this build does differently from the release (tools/packaging/build_hip_linux.sh):
#   - one GPU arch (the local card) instead of a family list: smaller binaries, shorter build
#   - host code: -O3 -march=native -mtune=native, ThinLTO (-flto=thin), section GC, identical code folding;
#     STRATA_PORTABLE=OFF, so ggml's CPU backend (engine and picture reader) is built for this CPU too
#   - device code: -O3 (the release default) for the local arch only
#   - mold as the linker (see LINKER below for how it meets LTO)
#   - ccache for C, C++ and HIP (CCACHE=auto: when installed)
#   - q4-lite's AVX-512 hybrid MoE worker only when this CPU has AVX-512 (it is runtime-gated anyway; on Zen 2/3 it is dead code)
#   - runs at low CPU and I/O priority (renice 19, ionice idle) so the desktop stays usable, and strips the binaries
#   - one run per build folder at a time (a lock): two ninja runs in one folder overwrite each other's objects
#   - the system ROCm through the binaries' rpath (no bundled libraries)
# The binaries are NOT portable: -march=native ties them to this CPU (or a newer one with the same ISA extensions).
#
# Settings (environment):
#   ROCM=/opt/rocm        ROCm root
#   ARCH=<auto>           GPU arch list for the device code (semicolon separated)
#   TARGETS="flash_next q4_lite inkling hy4 vision"   which programs to build (see above)
#   OUT=build/hip-native  the build folders (see above)
#   JOBS=$(nproc)
#   LTO=thin              thin | full | off
#   HIP_LTO=1             LTO for the host side of the .cu (HIP) files too; 0 keeps them as plain objects if your toolchain trips on it
#   AVX512=auto           auto | 1 | 0   (q4-lite's RDNA23 AVX-512 MoE worker)
#   LINKER=mold           mold | lld.  mold links LLVM bitcode (LTO) only through an LLVMgold.so of the SAME LLVM as the compiler, looked for in
#                         $ROCM/llvm/lib (or MOLD_LTO_PLUGIN=/path/LLVMgold.so).  ROCm ships none, and the system's (another LLVM) cannot read
#                         ROCm clang's bitcode, so with LTO on and no such plugin the link falls back to ld.lld with a warning.  LTO=off
#                         always links with mold.
#   CCACHE=auto           auto | 1 (required) | 0 (off)
#   UNROLL=1              -funroll-loops on the host (CPU) code
#   VECWIDTH=256          -mprefer-vector-width=N on the host C/C++ code (empty: none).  It caps the compiler's own vectorizing at
#                         N bits; it matters only on an AVX-512 CPU (on Zen 2/3 nothing is wider than 256 anyway), and Strata's
#                         AVX-512 kernels are hand-written intrinsics it does not touch
#   FAST_MATH=1           -ffast-math -fno-finite-math-only on the host C/C++ code only (never the GPU code).  It lets the compiler
#                         reorder float sums, so CPU-side results (the CPU expert rows, ggml-cpu) move in the last bits and
#                         STRATA_RDNA23_EXACT's "same answers as the switch-off path" no longer holds exactly.  Not measured faster on
#                         Strata.  FAST_MATH=0 for the exact build.
#   STRIP=1               strip --strip-unneeded the built binaries (0 keeps symbols: readable backtraces)
#   NICE=1                low CPU / I/O priority for the build (0: normal)
#   CLEAN=0               1: delete the build folders first
#   EXTRA_CMAKE=""        more cmake -D... arguments for every project (ENGINE_CMAKE / Q4LITE_CMAKE / VISION_CMAKE: for one kind)
#
# Run with STRATA_RDNA23=1 to take the RX 7900 XT / RX 6700 XT / RX 6750 XT / RX 6700 paths (STRATA_RDNA23_EXACT=1 for the exact subset).
set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROCM=${ROCM:-/opt/rocm}
OUT=${OUT:-$SRC/build/hip-native}
TARGETS=${TARGETS:-flash_next q4_lite inkling hy4 vision}
JOBS=${JOBS:-$(nproc)}
LTO=${LTO:-thin}
HIP_LTO=${HIP_LTO:-1}
AVX512=${AVX512:-auto}
LINKER=${LINKER:-mold}
CCACHE=${CCACHE:-auto}
CLEAN=${CLEAN:-0}
UNROLL=${UNROLL:-1}
VECWIDTH=${VECWIDTH-256}
FAST_MATH=${FAST_MATH:-1}
STRIP=${STRIP:-1}
NICE=${NICE:-1}

if [ "$NICE" = 1 ]; then
  renice -n 19 -p $$ >/dev/null 2>&1 || true
  ionice -c 3 -p $$ >/dev/null 2>&1 || ionice -c 2 -n 7 -p $$ >/dev/null 2>&1 || true
fi

die() { echo "build-strata-hip-native: $*" >&2; exit 1; }

[ -f "$SRC/engine/CMakeLists.txt" ] && [ -f "$SRC/engine/src/q4lite/CMakeLists.txt" ] || die "run from a Strata checkout"
CLANG=$ROCM/llvm/bin/clang
CLANGXX=$ROCM/llvm/bin/clang++
[ -x "$CLANGXX" ] || die "no ROCm clang++ at $CLANGXX (set ROCM=)"
command -v cmake >/dev/null || die "cmake not found"
command -v ninja >/dev/null || die "ninja not found"

want() { case " $TARGETS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
for t in $TARGETS; do
  case "$t" in flash_next|q4_lite|inkling|hy4|vision) ;; *) die "unknown target '$t' (flash_next q4_lite inkling hy4 vision)" ;; esac
done
[ -n "${TARGETS// /}" ] || die "TARGETS is empty"
[ -f "$SRC/terminal/tools/vision/CMakeLists.txt" ] || ! want vision || die "no terminal/tools/vision/CMakeLists.txt in this checkout"

# --- the GPU arch ---
if [ -z "${ARCH:-}" ]; then
  info=$("$ROCM/bin/rocminfo" 2>/dev/null || true)   # whole output first: an early-exiting reader would SIGPIPE it under pipefail
  ARCH=$(awk '/^ *Name: *gfx[0-9a-f]+/ {print $2; exit}' <<<"$info")
  [ -n "$ARCH" ] || die "could not detect the GPU arch with rocminfo; set ARCH=gfx...."
fi

# --- the AVX-512 worker ---
case "$AVX512" in
  auto) if grep -qw avx512f /proc/cpuinfo && grep -qw avx512_vnni /proc/cpuinfo; then AVX512_OPT=ON; else AVX512_OPT=OFF; fi ;;
  1|ON|on) AVX512_OPT=ON ;;
  *) AVX512_OPT=OFF ;;
esac

# --- compile flags ---
CPU_FLAGS="-O3 -DNDEBUG -march=native -mtune=native -fno-math-errno -ffunction-sections -fdata-sections"
[ "$UNROLL" = 1 ] && CPU_FLAGS="$CPU_FLAGS -funroll-loops"
HOST_MATH=""
[ -n "$VECWIDTH" ] && HOST_MATH="-mprefer-vector-width=$VECWIDTH"   # C/C++ only: an x86 option, kept out of the HIP (GPU) compile
[ "$FAST_MATH" = 1 ] && HOST_MATH="$HOST_MATH -ffast-math -fno-finite-math-only"
case "$LTO" in
  thin) LTO_FLAG="-flto=thin" ;;
  full) LTO_FLAG="-flto" ;;
  off)  LTO_FLAG="" ;;
  *) die "LTO=thin|full|off" ;;
esac
C_FLAGS="$CPU_FLAGS $HOST_MATH $LTO_FLAG"
CXX_FLAGS="$CPU_FLAGS $HOST_MATH $LTO_FLAG"
# HIP: the -march / -flto flags reach the host compile only; the device code is built for --offload-arch at -O3.  No -funroll-loops or
# fast math here: in a HIP compile those reach the GPU kernels too, whose unrolling is set by their own pragmas.
HIP_FLAGS="-O3 -DNDEBUG --rocm-path=$ROCM -march=native -mtune=native -fno-math-errno -ffunction-sections -fdata-sections"
[ "$HIP_LTO" = 1 ] && HIP_FLAGS="$HIP_FLAGS $LTO_FLAG"

# --- the linker ---
LINK_NOTE=""
USE_LD=$LINKER
case "$LINKER" in
  mold)
    command -v mold >/dev/null || die "LINKER=mold but mold is not installed (or set LINKER=lld)"
    if [ -n "$LTO_FLAG" ]; then
      PLUGIN=${MOLD_LTO_PLUGIN:-$ROCM/llvm/lib/LLVMgold.so}
      if [ ! -f "$PLUGIN" ]; then
        USE_LD=lld
        LINK_NOTE="mold cannot link ROCm clang's LTO bitcode (no LLVMgold.so for ROCm's LLVM at $PLUGIN): the LTO link uses ld.lld; LTO=off links with mold"
      fi
    fi ;;
  lld) ;;
  *) die "LINKER=mold|lld" ;;
esac

# link flags for one build folder (the ThinLTO cache lives in it)
ld_flags() {
  local dir=$1 f="-Wl,-O2 -Wl,--gc-sections -Wl,--icf=safe -Wl,--as-needed -Wl,-rpath,$ROCM/lib"
  if [ "$USE_LD" = mold ]; then
    f="-fuse-ld=mold -Wl,--threads=$JOBS $f"
    if [ -n "$LTO_FLAG" ]; then
      f="$f $LTO_FLAG -Wl,-plugin,$PLUGIN -Wl,-plugin-opt=O3 -Wl,-plugin-opt=jobs=$JOBS"
      [ "$LTO" = thin ] && f="$f -Wl,-plugin-opt=cache-dir=$dir/thinlto-cache"
    fi
  else
    f="-fuse-ld=lld $f"
    if [ -n "$LTO_FLAG" ]; then
      f="$f $LTO_FLAG -Wl,--thinlto-jobs=$JOBS -Wl,--lto-O3"
      [ "$LTO" = thin ] && f="$f -Wl,--thinlto-cache-dir=$dir/thinlto-cache"
    fi
  fi
  printf '%s' "$f"
}

# --- ccache ---
LAUNCHER=()
case "$CCACHE" in
  0|off) ;;
  1|on) command -v ccache >/dev/null || die "CCACHE=1 but ccache is not installed" ;&
  auto)
    if command -v ccache >/dev/null; then
      LAUNCHER=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
      # the checkout's path out of the hash, so another clone of the tree hits the same entries
      export CCACHE_BASEDIR=$SRC
    fi ;;
  *) die "CCACHE=auto|1|0" ;;
esac

# --- one run per build folder ---
mkdir -p "$OUT"
exec 9>"$OUT/.build.lock"
flock -n 9 || die "another build is running in $OUT (its lock: $OUT/.build.lock); wait for it or stop it"

echo "== Strata (HIP) native build"
echo "   targets  : $TARGETS"
echo "   GPU arch : $ARCH"
echo "   CPU      : $(awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo)"
echo "   LTO      : $LTO (HIP host side: $([ "$HIP_LTO" = 1 ] && [ -n "$LTO_FLAG" ] && echo on || echo off))"
echo "   AVX-512  : $AVX512_OPT (q4-lite worker)"
echo "   linker   : $USE_LD"
echo "   ccache   : $([ ${#LAUNCHER[@]} -gt 0 ] && echo on || echo off)"
echo "   host     : unroll=$UNROLL vector-width=${VECWIDTH:-default} fast-math=$FAST_MATH strip=$STRIP nice=$NICE"
echo "   out      : $OUT"
[ -n "$LINK_NOTE" ] && echo "   warning  : $LINK_NOTE" >&2

export HIP_PLATFORM=amd ROCM_PATH=$ROCM HIP_PATH=$ROCM

# the cmake arguments every project shares
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_C_COMPILER="$CLANG" -DCMAKE_CXX_COMPILER="$CLANGXX"
  -DCMAKE_HIP_COMPILER="$CLANGXX" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM"
  -DCMAKE_PREFIX_PATH="$ROCM"
  "-DCMAKE_C_FLAGS_RELEASE=$C_FLAGS"
  "-DCMAKE_HIP_FLAGS_RELEASE=$HIP_FLAGS"
  -DCMAKE_AR="$ROCM/llvm/bin/llvm-ar" -DCMAKE_RANLIB="$ROCM/llvm/bin/llvm-ranlib"
  "${LAUNCHER[@]}")

BUILT=()

# configure one tree: configure <source> <build dir> <cmake args...>
configure() {
  local src=$1 dir=$2; shift 2
  [ "$CLEAN" = 1 ] && rm -rf "$dir"
  mkdir -p "$dir"
  # shellcheck disable=SC2086
  cmake -S "$src" -B "$dir" "${COMMON[@]}" "-DCMAKE_EXE_LINKER_FLAGS=$(ld_flags "$dir")" "$@" ${EXTRA_CMAKE:-}
}

# the engine tree of one model shape: engine_tree <shape> <targets...>
engine_tree() {
  local shape=$1 dir=$OUT/engine-$1; shift
  local geo=() extra=()
  [ "$shape" != flash_next ] && geo=("-DSTRATA_GEOMETRY=$shape")
  if [ "$shape" = flash_next ]; then
    extra=("-DSTRATA_BUILD_HY4=$(want hy4 && echo ON || echo OFF)" "-DSTRATA_BUILD_INKLING=$(want inkling && echo ON || echo OFF)")
  else
    extra=(-DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_INKLING=OFF)       # the shape trees build only their strata
  fi
  echo; echo "== configure the engine ($shape)"
  # shellcheck disable=SC2086
  configure "$SRC/engine" "$dir" \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=OFF \
    "-DCMAKE_HIP_ARCHITECTURES=$ARCH" "${geo[@]}" "${extra[@]}" \
    "-DCMAKE_CXX_FLAGS_RELEASE=$CXX_FLAGS" ${ENGINE_CMAKE:-}
  echo "== build $* ($shape)"
  cmake --build "$dir" --target "$@" -j "$JOBS"
}

# --- the Flash-Next tree: strata, strata-inkling, strata-hy4 ---
FN_TARGETS=()
want flash_next && FN_TARGETS+=(strata)
want inkling && FN_TARGETS+=(strata-inkling)
want hy4 && FN_TARGETS+=(strata-hy4)
if [ ${#FN_TARGETS[@]} -gt 0 ]; then
  engine_tree flash_next "${FN_TARGETS[@]}"
  B=$OUT/engine-flash_next
  if want flash_next; then
    [ -x "$B/strata" ] || die "no binary at $B/strata"
    named=$("$B/strata" --geometry 2>/dev/null | head -n 1 || true)
    [ "$named" = flash_next ] || die "$B/strata --geometry says '$named', not flash_next"
    BUILT+=("$B/strata")
  fi
  if want inkling; then [ -x "$B/src/inkling2/strata-inkling" ] || die "no $B/src/inkling2/strata-inkling"; BUILT+=("$B/src/inkling2/strata-inkling"); fi
  if want hy4; then [ -x "$B/strata-hy4" ] || die "no $B/strata-hy4"; BUILT+=("$B/strata-hy4"); fi
fi

# --- q4_lite: strata at its geometry + strata-q4-lite ---
if want q4_lite; then
  engine_tree q4_lite strata
  B=$OUT/engine-q4_lite
  named=$("$B/strata" --geometry 2>/dev/null | head -n 1 || true)
  [ "$named" = q4_lite ] || die "$B/strata --geometry says '$named', not q4_lite"
  BUILT+=("$B/strata")

  B=$OUT/q4lite
  echo; echo "== configure strata-q4-lite"
  # shellcheck disable=SC2086
  configure "$SRC/engine/src/q4lite" "$B" \
    -DQ4LITE_HIP=ON "-DQ4LITE_HIP_ARCH=$ARCH" -DQ4LITE_RDNA23_AVX512=$AVX512_OPT \
    "-DCMAKE_CXX_FLAGS_RELEASE=$CXX_FLAGS -DSTRATA_GGUF_MAIN_DISABLED=1" ${Q4LITE_CMAKE:-}
  echo "== build strata-q4-lite"
  cmake --build "$B" --target strata-q4-lite -j "$JOBS"
  [ -x "$B/strata-q4-lite" ] || die "no binary at $B/strata-q4-lite"
  BUILT+=("$B/strata-q4-lite")
fi

# --- the picture readers (terminal/tools/vision): the CPU one and the HIP one ---
if want vision; then
  B=$OUT/vision-cpu
  echo; echo "== configure strata-vision (CPU)"
  # shellcheck disable=SC2086
  configure "$SRC/terminal/tools/vision" "$B" -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=OFF \
    "-DCMAKE_CXX_FLAGS_RELEASE=$CXX_FLAGS" ${VISION_CMAKE:-}
  echo "== build strata-vision (CPU)"
  cmake --build "$B" --target strata-vision -j "$JOBS"
  [ -x "$B/bin/strata-vision" ] || die "no $B/bin/strata-vision"
  BUILT+=("$B/bin/strata-vision")

  B=$OUT/vision-hip
  echo; echo "== configure strata-vision-hip (GPU)"
  # shellcheck disable=SC2086
  configure "$SRC/terminal/tools/vision" "$B" -DSTRATA_VISION_HIP=ON "-DSTRATA_VISION_HIP_ARCHS=$ARCH" -DSTRATA_PORTABLE=OFF \
    "-DCMAKE_CXX_FLAGS_RELEASE=$CXX_FLAGS" ${VISION_CMAKE:-}
  echo "== build strata-vision-hip (GPU)"
  cmake --build "$B" --target strata-vision -j "$JOBS"
  [ -x "$B/bin/strata-vision-hip" ] || die "no $B/bin/strata-vision-hip"
  BUILT+=("$B/bin/strata-vision-hip")
fi

echo
for b in "${BUILT[@]}"; do
  [ "$STRIP" = 1 ] && strip --strip-unneeded "$b"
  echo "== built $b ($(du -h "$b" | cut -f1))"
  timeout 20 "$b" --version </dev/null 2>/dev/null | head -n 1 || true
done
echo "Run with STRATA_RDNA23=1 for the RDNA2/3 card paths."
