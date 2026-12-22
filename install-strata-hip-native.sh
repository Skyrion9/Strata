#!/usr/bin/env bash
# install-strata-hip-native.sh - make the engines built by build-strata-hip-native.sh the ones `strata launch` (and the app) start.
#
#   ./install-strata-hip-native.sh             # install (or replace) every engine that was built, and switch to them
#   ./install-strata-hip-native.sh status      # what is installed and which engine starts
#   ./install-strata-hip-native.sh uninstall   # back to the released engines (`use newest`), then delete the local packages
#   TARGETS="q4_lite" ./install-strata-hip-native.sh   # only some of them
#
# TARGETS (default: all, each one installed when it was built):
#   flash_next  `strata` at the default shape (Qwen3.8-Flash-Next / Qwen3.6-35B-A3B) + the picture readers: the Strata engine,
#               through the Terminal's own `strata components add-build`  -> <components>/engine/<version>-linux-x86_64-hip-local/
#   q4_lite     `strata` at q4_lite + `strata-q4-lite` (+ the picture readers): the engine of the q4_lite shape (Qwen4-35B-A3B)
#   inkling     `strata-inkling`: the engine of the inkling2 shape (Inkling-2-Mini)
#   hy4         `strata-hy4`: the engine of the hy4 shape (Hy4-Flash)
# A shape's engine is a component of its own: <components>/shapes/<shape>/engine/<package>/ (terminal/strata_control/shape_engine.py).
# `add-build` installs only the Strata engine, so for a shape this script does by hand what add-build does: it copies the programs into a
# package folder with BUILD.json and an engine-component.json that lists every file's SHA-256, marked "local" and unsigned, checks it with
# the installed Terminal's own manifest reader, and switches to it with `strata components use <folder> --family shape:<shape>`.
#   - A local package is used only while it is the chosen one; Strata never picks it by itself.  `uninstall` (or
#     `strata components use newest --family qwen|shape:<shape>`) goes back to the released engines.
#   - `strata launch` still reads the update feed; a newer released engine is downloaded BESIDE a local one and the choice keeps the local
#     one.  For a shape, the feed install keeps its 2 newest packages, so after two newer releases a local shape package can be pruned and
#     the model then starts the released engine.  Run build + install again after a pull.
#   - The packages link to the system ROCm (/opt/rocm, through the binaries' rpath), not to bundled libraries like the released ones.
#   - STRATA_REQUIRE_SIGNED_COMPONENTS=1 refuses them, as it refuses every unsigned package.
#
# Settings (environment):
#   BUILD_OUT=build/hip-native        the build script's OUT
#   STRATA_COMPONENTS_DIR=<auto>      the component folder (default: ${XDG_DATA_HOME:-~/.local/share}/strata/components)
#   VARIANT=native                    the shape package folders' variant word
#   PIN=1                             0: install the shape packages without switching to them (add-build always switches)
#   CLEANUP=ask                       after an install, the OLDER local packages this script made for the same engine (never a
#                                     released one, never the one just installed, never one a running model uses): ask | yes | no.
#                                     `ask` asks once in a terminal (default no) and only lists them when there is none
set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ACTION=${1:-install}
BUILD_OUT=${BUILD_OUT:-$SRC/build/hip-native}
COMPONENTS=${STRATA_COMPONENTS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/strata/components}
VARIANT=${VARIANT:-native}
PIN=${PIN:-1}
CLEANUP=${CLEANUP:-ask}
case "$CLEANUP" in ask|yes|no) ;; *) echo "install-strata-hip-native: CLEANUP must be ask, yes or no (not '$CLEANUP')" >&2; exit 1 ;; esac
PLATFORM=linux-x86_64
EXPLICIT=${TARGETS:+1}
TARGETS=${TARGETS:-flash_next q4_lite inkling hy4}

die() { echo "install-strata-hip-native: $*" >&2; exit 1; }
say() { echo; echo "== $*"; }
want() { case " $TARGETS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
for t in $TARGETS; do case "$t" in flash_next|q4_lite|inkling|hy4) ;; *) die "unknown target '$t' (flash_next q4_lite inkling hy4)" ;; esac; done

command -v strata >/dev/null || die "the Strata Terminal is not installed (no \`strata\` on PATH): install it first (docs/INSTALL.md)"
command -v python3 >/dev/null || die "python3 not found"

# The installed Terminal's python and strata_control: every package is checked with the same reader a start uses
term_line=$(strata --version 2>/dev/null | head -n 1 || true)
TERM_PY=$(sed -n 's/.* at \(\/[^)]*\)).*/\1/p' <<<"$term_line")
TERM_DIR=""
if [ -n "$TERM_PY" ] && [ -x "$TERM_PY" ]; then
  TERM_DIR=$(cd "$(dirname "$TERM_PY")/../.." && pwd)
  [ -f "$TERM_DIR/strata_control/shape_engine.py" ] || TERM_DIR=""
fi
[ -n "$TERM_DIR" ] || die "could not find the installed Terminal's strata_control (from \`strata --version\`: '$term_line')"

ENGINES=$COMPONENTS/engine
shape_engines() { echo "$COMPONENTS/shapes/$1/engine"; }
shape_of() { case "$1" in inkling) echo inkling2 ;; *) echo "$1" ;; esac; }       # target -> shape name
comp_of() { case "$1" in q4_lite) echo strata-q4-lite ;; inkling2) echo strata-inkling ;; hy4) echo strata-hy4 ;; esac; }

# true when a running process has its program in folder $1 (a running engine must not lose its files)
in_use() {
  local dir exe pid
  dir=$(cd "$1" 2>/dev/null && pwd -P) || return 1
  for pid in /proc/[0-9]*; do
    exe=$(readlink "$pid/exe" 2>/dev/null) || continue
    case "$exe" in "$dir"/*) return 0 ;; esac
  done
  return 1
}

# the version a program says (`<name> 0.1.77 ...`)
version_of() { timeout 20 "$1" --version </dev/null 2>/dev/null | head -n 3 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?' | head -n 1 || true; }

ARCHS=""
for c in "$BUILD_OUT"/engine-*/CMakeCache.txt "$BUILD_OUT"/q4lite/CMakeCache.txt; do
  [ -f "$c" ] || continue
  ARCHS=$(sed -n 's/^CMAKE_HIP_ARCHITECTURES:[A-Z]*=//p' "$c" | head -n 1)
  [ -n "$ARCHS" ] && break
done
COMMIT=$(git -C "$SRC" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
git -C "$SRC" diff --quiet HEAD -- engine terminal/tools/vision 2>/dev/null || COMMIT="$COMMIT+dirty"

VISION_CPU=$BUILD_OUT/vision-cpu/bin/strata-vision
VISION_HIP=$BUILD_OUT/vision-hip/bin/strata-vision-hip
have_vision() { [ -x "$VISION_CPU" ] && [ -x "$VISION_HIP" ]; }

# BUILD.json for a package folder: write_build <dir> <version> <geometry|-> <with vision 0|1>
write_build() {
  python3 -I - "$@" "$ARCHS" "$COMMIT" "$VARIANT" <<'PY'
import json, sys
from pathlib import Path
folder, version, geometry, vision, archs, commit, variant = sys.argv[1:8]
arch_list = [a for a in archs.replace(",", ";").split(";") if a]
build = {"version": version, "source": "local " + commit, "variant": variant, "backend": "hip", "archs": arch_list, "portable": False,
         "notes": "build-strata-hip-native.sh: -march=native, ThinLTO, system ROCm"}
if geometry != "-":
    build["geometry"] = geometry
if vision == "1":
    build.update({"vision": "gpu", "vision_cpu": "strata-vision", "vision_gpu": "strata-vision-hip", "vision_archs": arch_list})
else:
    build["vision"] = "off"
(Path(folder) / "BUILD.json").write_text(json.dumps(build, indent=1) + "\n", encoding="utf-8")
PY
}

# ============================================================================================== status / uninstall
case "$ACTION" in
  status)
    say "the Strata engine's packages ($ENGINES)"
    ls -1 "$ENGINES" 2>/dev/null || echo "   (none)"
    for s in q4_lite inkling2 hy4; do
      say "the $s shape's packages ($(shape_engines "$s"))"
      ls -1 "$(shape_engines "$s")" 2>/dev/null || echo "   (none)"
    done
    say "what starts"
    strata components engines --components-dir "$COMPONENTS"
    exit 0 ;;
  uninstall)
    if want flash_next; then
      folders=$([ -d "$ENGINES" ] && find "$ENGINES" -mindepth 1 -maxdepth 1 -type d -name "*-hip-local" -printf '%f\n' | sort || true)
      if [ -n "$folders" ]; then
        say "the Strata engine: back to the released one"
        strata components use newest --family qwen --components-dir "$COMPONENTS" ||
          die "the switch back was refused (a model running? \`strata launch --stop\` first)"
        for f in $folders; do
          strata components remove "$f" --family qwen --components-dir "$COMPONENTS" || die "could not remove $f"
        done
      fi
    fi
    for t in q4_lite inkling hy4; do
      want "$t" || continue
      s=$(shape_of "$t"); dir=$(shape_engines "$s")
      folders=$([ -d "$dir" ] && find "$dir" -mindepth 1 -maxdepth 1 -type d -name "*-hip-$VARIANT-local" -printf '%f\n' | sort || true)
      [ -n "$folders" ] || continue
      say "the $s shape: back to the released engine"
      strata components use newest --family "shape:$s" --components-dir "$COMPONENTS" ||
        echo "   (no released $s engine is installed: \`strata launch\` fetches one when a $s model is chosen)"
      for f in $folders; do
        in_use "$dir/$f" && die "$f is running a model: \`strata launch --stop\` and run uninstall again"
        rm -rf "${dir:?}/$f"
        echo "   removed $f"
      done
    done
    echo; strata components engines --components-dir "$COMPONENTS" || true
    exit 0 ;;
  install) ;;
  *) die "unknown action '$ACTION' (install | status | uninstall)" ;;
esac

[ -n "$ARCHS" ] || die "no build in $BUILD_OUT (no CMakeCache.txt with the GPU archs): run ./build-strata-hip-native.sh first"
INSTALLED=()
KEPT=()   # family|folder of its packages|package just installed|name pattern of this script's packages

# ============================================================================================== the Strata engine (flash_next)
install_flash_next() {
  local exe=$BUILD_OUT/engine-flash_next/strata version stage vision=0 folder
  [ -x "$exe" ] || { [ -n "$EXPLICIT" ] && die "no $exe: build it first (TARGETS=flash_next)"; echo "   (flash_next not built: skipped)"; return 0; }
  [ "$("$exe" --geometry 2>/dev/null | head -n 1)" = flash_next ] || die "$exe is not built for the flash_next shape"
  version=$(version_of "$exe"); [ -n "$version" ] || die "$exe --version names no version"
  say "the Strata engine $version (flash_next) through \`strata components add-build\`"
  stage=$BUILD_OUT/pkg-flash_next
  rm -rf "$stage"; mkdir -p "$stage"
  cp -p "$exe" "$stage/strata"
  if have_vision; then cp -p "$VISION_CPU" "$VISION_HIP" "$stage/"; vision=1; else echo "   (no picture readers built: the package reads no pictures)"; fi
  write_build "$stage" "$version" flash_next "$vision"
  folder="$version-$PLATFORM-hip-local"                       # the name add-build gives it (local_engine.py)
  if [ -d "$ENGINES/$folder" ]; then
    in_use "$ENGINES/$folder" && die "$folder is running a model: stop it first (strata launch --stop)"
    rm -rf "${ENGINES:?}/$folder"                              # our own local package of the same version: replaced
    echo "   replacing $folder"
  fi
  strata components add-build "$stage" --components-dir "$COMPONENTS" ||
    die "add-build refused the engine (a model running? \`strata launch --stop\` first)"
  INSTALLED+=("Strata engine $folder")
  KEPT+=("qwen|$ENGINES|$folder|*-hip-local")
}

# ============================================================================================== a shape's engine
# install_shape <target> <entrypoint> <program path>... (the first program is the entrypoint)
install_shape() {
  local target=$1 entry=$2; shift 2
  local shape comp dir version stage folder p vision=0 geometry="-"
  shape=$(shape_of "$target"); comp=$(comp_of "$shape"); dir=$(shape_engines "$shape")
  for p in "$@"; do
    [ -x "$p" ] || { [ -n "$EXPLICIT" ] && die "no $p: build it first (TARGETS=$target)"; echo "   ($target not built: skipped)"; return 0; }
  done
  version=$(version_of "$1"); [ -n "$version" ] || die "$1 --version names no version"
  if [ "$shape" = q4_lite ]; then
    geometry=q4_lite
    [ "$("$1" --geometry 2>/dev/null | head -n 1)" = q4_lite ] || die "$1 is not built for the q4_lite shape"
    [ "$(version_of "$2")" = "$version" ] || die "strata-q4-lite is not version $version (rebuild both)"
  fi
  folder="$version-$PLATFORM-hip-$VARIANT-local"
  say "the $shape engine $version ($comp) -> $folder"
  mkdir -p "$dir"
  rm -rf "$dir"/.stage-"$VARIANT"-* "$dir"/.old-"$VARIANT"-*      # leftovers of a run that stopped half way
  stage=$(mktemp -d "$dir/.stage-$VARIANT-XXXXXX")              # a dot folder: the engine scan skips it
  for p in "$@"; do cp -p "$p" "$stage/"; chmod 0755 "$stage/$(basename "$p")"; done
  if [ "$shape" = q4_lite ] && have_vision; then cp -p "$VISION_CPU" "$VISION_HIP" "$stage/"; vision=1; fi
  write_build "$stage" "$version" "$geometry" "$vision"

  python3 -I - "$stage" "$version" "$PLATFORM" "$ARCHS" "$COMMIT" "$VARIANT" "$shape" "$comp" "$entry" <<'PY'
import hashlib, json, sys
from pathlib import Path
stage, version, platform, archs, commit, variant, shape, comp, entry = sys.argv[1:10]
stage = Path(stage)
files = []
for path in sorted(stage.iterdir()):
    if path.is_file() and path.name != "engine-component.json":
        data = path.read_bytes()
        files.append({"path": path.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
manifest = {"schema_version": 2, "id": comp, "name": comp, "shape": shape, "version": version, "platform": platform, "backend": "hip",
            "archs": [a for a in archs.replace(",", ";").split(";") if a], "min_driver": {}, "build_id": "local:" + commit,
            "min_runtime": None, "entrypoint": entry, "variant": variant, "files": files, "signature": None, "local": True,
            "notes": "built on this computer (build-strata-hip-native.sh, install-strata-hip-native.sh); not signed by Strata"}
(stage / "engine-component.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
PY
  "$TERM_PY" -I - "$TERM_DIR" "$stage" "$comp" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from strata_control import engine_component as ec
c = ec.read_manifest(Path(sys.argv[2]), sys.argv[3])
ec.verify(c, full=True)
assert c.local and c.shape, "the package does not read as a local shape engine"
print(f"   manifest ok: {c.id} {c.version} {c.platform}-{c.backend} {','.join(c.archs)} shape={c.shape} local={c.local}")
PY
  ( cd "$stage" && timeout 20 "./$entry" --version </dev/null >/dev/null ) || die "$entry does not start from its package folder"

  if [ -d "$dir/$folder" ]; then
    in_use "$dir/$folder" && die "$folder is running a model: stop it first (strata launch --stop)"
    local old; old=$(mktemp -d "$dir/.old-$VARIANT-XXXXXX")
    mv "$dir/$folder" "$old/"; mv "$stage" "$dir/$folder"; rm -rf "$old"
    echo "   replaced $folder"
  else
    mv "$stage" "$dir/$folder"
    echo "   installed $dir/$folder"
  fi
  if [ "$PIN" = 1 ]; then
    strata components use "$folder" --family "shape:$shape" --components-dir "$COMPONENTS" ||
      die "the switch to $folder was refused (a model running? \`strata launch --stop\` and run this again)"
  fi
  INSTALLED+=("$shape engine $folder")
  KEPT+=("shape:$shape|$dir|$folder|*-hip-$VARIANT-local")
}

# ============================================================================================== older local packages
# For each engine just installed: the other local packages this script made for it (same name pattern), oldest first.
# Released packages never match the patterns (they carry no `-local`), and the update feed keeps their count itself.
cleanup_old() {
  local entry family dir keep pattern f
  local -a old_family=() old_dir=() old_name=() busy=()
  for entry in "${KEPT[@]}"; do
    IFS='|' read -r family dir keep pattern <<<"$entry"
    [ -d "$dir" ] || continue
    while IFS= read -r f; do
      [ -n "$f" ] && [ "$f" != "$keep" ] || continue
      if in_use "$dir/$f"; then busy+=("$f"); continue; fi
      old_family+=("$family"); old_dir+=("$dir"); old_name+=("$f")
    done < <(find "$dir" -mindepth 1 -maxdepth 1 -type d -name "$pattern" -printf '%f\n' | sort -V)
  done
  [ ${#busy[@]} -eq 0 ] || printf '   (kept, a running model uses it: %s)\n' "${busy[@]}"
  [ ${#old_name[@]} -gt 0 ] || return 0
  say "older local packages (the ones just installed stay)"
  local i; for i in "${!old_name[@]}"; do echo "   ${old_dir[$i]}/${old_name[$i]}"; done
  local go=$CLEANUP
  if [ "$go" = ask ]; then
    if [ -t 0 ] && [ -t 1 ]; then
      local answer=""
      read -r -p "Remove these ${#old_name[@]} older local package(s)? [y/N] " answer || answer=""
      case "$answer" in y|Y|yes|YES) go=yes ;; *) go=no ;; esac
    else
      echo "   (not a terminal: nothing removed; CLEANUP=yes removes them on the next install)"
      return 0
    fi
  fi
  [ "$go" = yes ] || { echo "   kept"; return 0; }
  for i in "${!old_name[@]}"; do
    if [ "${old_family[$i]}" = qwen ]; then
      strata components remove "${old_name[$i]}" --family qwen --components-dir "$COMPONENTS" >/dev/null ||
        { echo "   could not remove ${old_name[$i]} (strata components remove refused it)"; continue; }
    else
      in_use "${old_dir[$i]}/${old_name[$i]}" && { echo "   kept ${old_name[$i]}: a model started from it meanwhile"; continue; }
      rm -rf "${old_dir[$i]:?}/${old_name[$i]:?}"
    fi
    echo "   removed ${old_name[$i]}"
  done
}

want flash_next && install_flash_next
want q4_lite && install_shape q4_lite strata "$BUILD_OUT/engine-q4_lite/strata" "$BUILD_OUT/q4lite/strata-q4-lite"
want inkling && install_shape inkling strata-inkling "$BUILD_OUT/engine-flash_next/src/inkling2/strata-inkling"
want hy4 && install_shape hy4 strata-hy4 "$BUILD_OUT/engine-flash_next/strata-hy4"

say "what starts now"
strata components engines --components-dir "$COMPONENTS" || true
echo
if [ ${#INSTALLED[@]} -eq 0 ]; then
  echo "Nothing was installed: build first (./build-strata-hip-native.sh)."
  exit 1
fi
printf 'Installed and in use:\n'; printf '  - %s\n' "${INSTALLED[@]}"
cleanup_old
echo
cat <<EOF
\`strata launch\` and the app start these for their models from now on.
  - The RX 6700 / 6700 XT / 6750 XT / 7900 XT paths are opt-in: start with STRATA_RDNA23=1 in the environment
    (STRATA_RDNA23_EXACT=1 for the exact subset), e.g.  STRATA_RDNA23=1 strata launch ...
  - Back to the released engines:  ./install-strata-hip-native.sh uninstall
EOF
