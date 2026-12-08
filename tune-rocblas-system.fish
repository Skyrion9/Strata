#!/usr/bin/fish
# tune-rocblas-system.fish - the rocBLAS tuning table (STRATA_ROCBLAS_TUNING) for an engine built by build-strata-hip-native.sh, which
# links the SYSTEM rocBLAS (/opt/rocm). A table is valid for one GPU architecture and one rocBLAS build only (src/prefill/rocblas_tuning.hpp):
# a table made against a released engine's bundled rocBLAS is refused by this build ("rocBLAS version mismatch") and the default kernels run.
#
#   ./tune-rocblas-system.fish <model folder>                    # every token bucket: the table serves any --prefill
#   ./tune-rocblas-system.fish <model folder> --prefill 1024     # only the buckets a --prefill 1024 engine runs (faster)
#   ./tune-rocblas-system.fish <model folder> --prefill auto     # --prefill from the folder's run configs (strata-*.json)
# <model folder>: the folder of the run config; its logs/strata-*.log are read.
#
# Writes <model folder>/<arch>-rocblas-system.txt; point STRATA_ROCBLAS_TUNING at it in the run config. Stop the engine first: the tuner
# times kernels and anything else on the GPU skews them.
#   - tune_rocblas (terminal/tools/hip/tune_rocblas.cpp) is built against the system ROCm into build/hip-native/tools/ when missing, and run
#     with LD_LIBRARY_PATH=$ROCM/lib; the script stops if it would load another rocBLAS
#   - shapes: the Qwen4-35B-A3B (q4_lite) prompt GEMMs below + the shapes the logs show (an earlier table's shapes only without logs)
#   - token buckets: all of them unless --prefill is given (see the token buckets below)
#   - PASS 1 (the tool's built-in shapes, the Flash-Next 2560 family) is off for a q4_lite model: RUN_BUILTIN 1 keeps it
#   - PASS 0 (hot buckets, from the logs' "default kernel; no row" lines) is off: those buckets are in PASS 2's grid at the same min-gain;
#     RUN_HOT 1 keeps it for its diagnosis

set SRC (realpath (dirname (status --current-filename)))
set ROCM /opt/rocm
set -q ROCM_PATH; and set ROCM $ROCM_PATH
set ROCM_LIB "$ROCM/lib"

argparse 'p/prefill=' 't/tokens=' 'h/help' -- $argv
or exit 2
if set -q _flag_help
    echo "usage: tune-rocblas-system.fish <model folder> [--prefill N|auto | --tokens T1,T2,...]"
    echo "  --prefill N      tune the token buckets up to the first one >= N (the engine's --prefill; a chunk's T never passes it)"
    echo "  --prefill auto   N from the run configs' --prefill (strata-*.json), else the largest T the logs show"
    echo "  --tokens LIST    exactly these buckets, comma separated (16,32,64,...,1536); the engine takes the nearest one"
    echo "  (neither)        every bucket, 16 ... 16384: the table serves any --prefill"
    exit 0
end
set PREFILL ""
set -q _flag_prefill; and set PREFILL $_flag_prefill
set TOKEN_LIST ""
set -q _flag_tokens; and set TOKEN_LIST $_flag_tokens
# one value each: "--prefill 16 32 64" would take 16 and leave the rest unread (it then tunes bucket 16 alone)
if test (count $argv) -gt 1
    echo "ERROR: unexpected arguments: $argv[2..-1] (--prefill takes one number; a list of buckets is --tokens 16,32,64,...)"
    exit 2
end
if test -n "$PREFILL"; and test -n "$TOKEN_LIST"
    echo "ERROR: --prefill and --tokens both choose the buckets: give one of them."
    exit 2
end

set MODEL_DIR $argv[1]
if test -z "$MODEL_DIR"; or not test -d "$MODEL_DIR"
    echo "usage: tune-rocblas-system.fish <model folder> [--prefill N|auto]   (the folder with the run config and its logs/; --help)"
    exit 2
end
set MODEL_DIR (realpath "$MODEL_DIR")
set LOG_DIR "$MODEL_DIR/logs"

set ARCH (env LD_LIBRARY_PATH= "$ROCM/bin/rocminfo" 2>/dev/null | string match -r -g '^\s*Name:\s*(gfx[0-9a-f]+)' | head -n 1)
if test -z "$ARCH"
    echo "ERROR: rocminfo shows no AMD GPU."
    exit 1
end
set OUTPUT "$MODEL_DIR/$ARCH-rocblas-system.txt"
set OLD_TABLES (find "$MODEL_DIR" -maxdepth 2 -type f -name '*rocblas*.txt' ! -path "$OUTPUT" ! -name '*.bak*' -print)

set TUNER "$SRC/build/hip-native/tools/tune_rocblas"
if not test -x "$TUNER"
    echo "Building tune_rocblas against $ROCM ..."
    mkdir -p (dirname "$TUNER")
    "$ROCM/bin/hipcc" -O3 -std=c++17 -march=native --offload-arch=$ARCH -w "$SRC/terminal/tools/hip/tune_rocblas.cpp" \
        -I"$ROCM/include" -L"$ROCM_LIB" -lrocblas -Wl,-rpath,"$ROCM_LIB" -o "$TUNER"
    or begin
        echo "ERROR: tune_rocblas did not build."
        exit 1
    end
end

set MIN_GAIN 1.01
set HOT_THRESHOLD 20
set RUN_BUILTIN 0
set RUN_HOT 0
set SHUTDOWN_AFTER_TUNING 0

set ALL_TOKENS \
    16 32 64 128 \
    256 512 768 1024 \
    1536 2048 4096 8192 \
    10240 12288 14336 16384

set SHAPES \
    256,8192,256 \
    8192,256,8192 \
    4,8192,4 \
    8192,2048,8192 \
    4096,2048,4096 \
    32,2048,64 \
    2048,4096,2048 \
    256,2048,256 \
    1,2048,1 \
    512,2048,512 \
    2048,512,2048 \
    1024,2048,1024 \
    2048,2048,2048 \
    128,2048,128

set -gx LD_LIBRARY_PATH $ROCM_LIB

# the tuner must load the system rocBLAS, not one bundled with a released engine
set RESOLVED (ldd "$TUNER" | string match -r 'librocblas\.so\S* => (\S+)')
if not string match -q "$ROCM_LIB/*" -- $RESOLVED[2]
    echo "ERROR: tune_rocblas loads rocBLAS from '$RESOLVED[2]', not $ROCM_LIB."
    exit 1
end
echo "rocBLAS:      $RESOLVED[2]"

set LOG_FILES (find "$LOG_DIR" -maxdepth 1 -type f -name 'strata-*.log' -print)

# --- token buckets: every bucket, or up to the first bucket >= the --prefill asked for ---
# A prompt chunk's T never passes the engine's --prefill (each session of a log tops out at exactly its --prefill), so a table for one
# --prefill needs no bucket above it; the engine takes the nearest bucket, so the one at or above --prefill covers the top.
#   (no --prefill)    every bucket, 16 ... 16384: the table serves any --prefill
#   --prefill N       up to the first bucket >= N
#   --prefill auto    N = the largest --prefill of the model folder's run configs (strata-*.json), else the largest T its logs show
#                     (a log can hold sessions with an older, larger --prefill: the run configs win)
set MAX_T 0
set MAX_T_FROM "no --prefill: every bucket"
if test "$PREFILL" = auto
    set CONFIGS (find "$MODEL_DIR" -maxdepth 1 -type f -name 'strata-*.json' -print)
    if test (count $CONFIGS) -gt 0
        set MAX_T (python3 -I -c '
import json, sys
m = 0
for f in sys.argv[1:]:
    try:
        d = json.load(open(f, encoding="utf-8-sig"))
    except (OSError, ValueError):
        continue
    for key in ("args", "user_args"):
        a = d.get(key) or []
        for i, x in enumerate(a[:-1]):
            if x == "--prefill":
                try:
                    m = max(m, int(a[i + 1]))
                except (TypeError, ValueError):
                    pass
print(m)' $CONFIGS)
        set MAX_T_FROM "--prefill auto: the run configs' --prefill"
    end
    if test "$MAX_T" -eq 0; and test (count $LOG_FILES) -gt 0
        set MAX_T (awk '/prefill gemm: rocBLAS/ { for (i = 1; i <= NF; i++) if ($i ~ /^T=[0-9]+$/) { t = substr($i, 3) + 0; if (t > m) m = t } } END { print m + 0 }' $LOG_FILES)
        set MAX_T_FROM "--prefill auto: the logs' largest T"
    end
    if test "$MAX_T" -eq 0
        set MAX_T_FROM "--prefill auto found none: every bucket"
    end
else if test -n "$TOKEN_LIST"
    if not string match -qr '^[1-9][0-9]*(,[1-9][0-9]*)*$' -- "$TOKEN_LIST"
        echo "ERROR: --tokens takes token counts separated by commas (16,32,64), not '$TOKEN_LIST'."
        exit 2
    end
    set MAX_T_FROM "--tokens $TOKEN_LIST"
else if test -n "$PREFILL"
    if not string match -qr '^[1-9][0-9]*$' -- "$PREFILL"
        echo "ERROR: --prefill takes a token count or auto, not '$PREFILL'."
        exit 2
    end
    set MAX_T $PREFILL
    set MAX_T_FROM "--prefill $PREFILL"
end
set TOKENS
if test -n "$TOKEN_LIST"
    set TOKENS (string split , -- $TOKEN_LIST | sort -n -u)
else if test "$MAX_T" -gt 0
    for t in $ALL_TOKENS
        set -a TOKENS $t
        if test $t -ge $MAX_T
            break
        end
    end
else
    set TOKENS $ALL_TOKENS
end
set TOKEN_CSV (string join , $TOKENS)

# --- shapes: hardcoded + earlier tables + logs ---
set OLD_SHAPES
for f in $OLD_TABLES
    if test -f "$f"
        set -a OLD_SHAPES (awk '/^f16o / {print $2 "," $3 "," $4}' "$f")
    end
end
set LOG_SHAPES
set HOT_PAIRS
if test (count $LOG_FILES) -gt 0
    set LOG_SHAPES (awk '
        /prefill gemm: rocBLAS/ {
            n = k = ldy = ""
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^N=[0-9]+$/)       { n = substr($i, 3) }
                else if ($i ~ /^K=[0-9]+$/)  { k = substr($i, 3) }
                else if ($i ~ /^ldy=[0-9]+$/){ ldy = substr($i, 5) }
            }
            if (n != "" && k != "" && ldy != "") print n "," k "," ldy
        }
    ' $LOG_FILES)
    set HOT_PAIRS (awk -v tokens="$TOKEN_CSV" '
        /default kernel; no row for/ {
            t = n = k = ldy = ""
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^T=[0-9]+$/)       { t = substr($i, 3) }
                if ($i ~ /^N=[0-9]+$/)       { n = substr($i, 3) }
                if ($i ~ /^K=[0-9]+$/)       { k = substr($i, 3) }
                if ($i ~ /^ldy=[0-9]+$/)     { ldy = substr($i, 5) }
            }
            if (t == "" || n == "" || k == "") next
            nt = split(tokens, tk, ",")
            best = tk[1]; bestd = t - tk[1]; if (bestd < 0) bestd = -bestd
            for (j = 2; j <= nt; j++) { d = t - tk[j]; if (d < 0) d = -d; if (d < bestd) { bestd = d; best = tk[j] } }
            count[n "," k "," ldy "," best]++
        }
        END { for (key in count) print count[key], key }
    ' $LOG_FILES | sort -rn)
end
# the logs say which shapes this model runs; an earlier table's shapes count only without them (a table made with PASS 1 holds the
# Flash-Next shapes too, which would bring them back into PASS 2)
if test (count $LOG_SHAPES) -gt 0
    set OLD_SHAPES
end
set ALL_SHAPES (printf '%s\n' $SHAPES $OLD_SHAPES $LOG_SHAPES | sort -u)

set CASES
for t in $TOKENS
    for shape in $ALL_SHAPES
        set -a CASES --case "$t,$shape"
    end
end
set HOT_CASES
if test "$RUN_HOT" -eq 1
    for pair in $HOT_PAIRS
        set parts (string split " " $pair)
        if test $parts[1] -ge $HOT_THRESHOLD
            set rf (string split "," $parts[2])
            set -a HOT_CASES --case "$rf[4],$rf[1],$rf[2],$rf[3]"
        end
    end
end

set WORK_DIR (mktemp -d /tmp/strata-rocblas.XXXXXX)
or exit 1
set BASELINE "$WORK_DIR/builtin.txt"
set CUSTOM   "$WORK_DIR/custom.txt"
set CUSTOMLOG "$WORK_DIR/custom.log"
set HOTOUT   "$WORK_DIR/hot.txt"
set HOTLOG   "$WORK_DIR/hot.log"
set MERGED   "$WORK_DIR/merged.txt"

if test -f "$OUTPUT"
    cp "$OUTPUT" "$OUTPUT.bak"
    or exit 1
end

echo ""
echo "======================================"
echo "   ROCBLAS TUNING (system rocBLAS)"
echo "======================================"
echo "Architecture: $ARCH"
echo "Prefill:      $MAX_T_FROM"
echo "Tokens:       $TOKEN_CSV"
echo "Min gain:     $MIN_GAIN"
echo "Shapes:       "(count $ALL_SHAPES)
echo "Full cases:   "(math (count $CASES) / 2)
echo "Built-in:     "(test "$RUN_BUILTIN" -eq 1; and echo on; or echo off)
echo "Hot cases:    "(math (count $HOT_CASES) / 2)" (RUN_HOT $RUN_HOT)"
echo ""

if test (count $HOT_CASES) -gt 0
    echo "PASS 0: Calibrating hot buckets..."
    $TUNER $HOT_CASES --min-gain $MIN_GAIN --tuning-out "$HOTOUT" 2>&1 | tee "$HOTLOG"
    if not test -s "$HOTOUT"
        echo "ERROR: Hot calibration produced no output."
        exit 1
    end
end

if test "$RUN_BUILTIN" -eq 1
    echo ""
    echo "PASS 1: Calibrating built-in GEMM geometries..."
    if not $TUNER --tokens "$TOKEN_CSV" --min-gain $MIN_GAIN --tuning-out "$BASELINE"
        echo "ERROR: Built-in calibration failed."
        exit 1
    end
end

echo ""
echo "PASS 2: Calibrating model geometries..."
$TUNER $CASES --min-gain $MIN_GAIN --tuning-out "$CUSTOM" 2>&1 | tee "$CUSTOMLOG"
if not test -s "$CUSTOM"
    echo "ERROR: Custom calibration failed."
    exit 1
end

# every pass must name the same architecture and rocBLAS build (line 4: the header)
set META (sed -n '4p' "$CUSTOM")
for f in "$BASELINE" "$HOTOUT"
    if test -s "$f"; and test (sed -n '4p' "$f") != "$META"
        echo "ERROR: Architecture or rocBLAS version mismatch between passes."
        exit 1
    end
end

# merge: hot > custom > built-in (first occurrence of a key wins)
begin
    head -n 4 "$CUSTOM"
    test -s "$HOTOUT"; and tail -n +5 "$HOTOUT"
    tail -n +5 "$CUSTOM"
    test -s "$BASELINE"; and tail -n +5 "$BASELINE"
end | awk '
    NR <= 4 { print; next }
    { key = $1 SUBSEP $2 SUBSEP $3 SUBSEP $4 SUBSEP $5; if (!seen[key]++) print }
' > "$MERGED"

set ROWS (grep -c '^f16o ' "$MERGED")
if test "$ROWS" -lt 1
    echo "ERROR: No calibration rows generated."
    exit 1
end
mv "$MERGED" "$OUTPUT"
or exit 1

if test -s "$HOTLOG"
    echo ""
    echo "======================================"
    echo "       HOT BUCKET DIAGNOSIS"
    echo "======================================"
    awk '
        /^case /        { rej = 0 }
        /REJECT/        { rej++ }
        /^keep_default/ { printf "  DEFAULT  %s %s %s %s   (candidates rejected: %d)\n", $2, $3, $4, $5, rej }
        /^best /        { printf "  TUNED    %s %s %s %s\n", $2, $3, $4, $5 }
    ' "$HOTLOG"
end

echo ""
echo "======================================"
echo "       CALIBRATION COMPLETE"
echo "======================================"
echo "Header:      $META"
echo "Final rows:  $ROWS"
echo "With solution: "(grep -c ' ms -> ' "$OUTPUT")
echo "Kept default: "(grep -c ' default ' "$OUTPUT")
echo "Table:       $OUTPUT"
echo "Pass 2 log:  $CUSTOMLOG"
echo ""
echo "Use it: set STRATA_ROCBLAS_TUNING to $OUTPUT in the run config, then check"
echo "        'rocBLAS tuning summary tuned_launches=N fallbacks=0' with N > 0 after a prompt."

if test "$SHUTDOWN_AFTER_TUNING" -eq 1
    sudo shutdown -h +5; and echo "Shutdown scheduled in 5 minutes."
end
