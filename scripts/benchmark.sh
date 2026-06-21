#!/bin/bash
# benchmark.sh — Recogida de datos para el TFG
#
# Uso: ./benchmark.sh
# Salida:
#   results/<timestamp>/data.csv   — tiempos extraidos de perf
#   results/<timestamp>/raw/       — ficheros perf individuales
#
# Requisitos previos:
#   echo -1 > /proc/sys/kernel/perf_event_paranoid

set -euo pipefail

BENCH="./bench.elf"
REPS=30
EVENTS="cycles,instructions,cache-references,cache-misses,branch-instructions,branch-misses"

OUTDIR="results/$(date +%Y%m%d_%H%M%S)"
RAW="$OUTDIR/raw"
DATA_CSV="$OUTDIR/data.csv"

mkdir -p "$OUTDIR" "$RAW"

echo "kernel;version;threads;size;tap;time-min;time-max;time-mean;cycles;instructions;cache-references;cache-misses;branch-instructions;branch-misses"  > "$DATA_CSV"

# ------------------------------------------------------------------ #
# run <kernel> <version> <threads> <size> [tap]
# ------------------------------------------------------------------ #
run() {
    local kernel="$1" version="$2" threads="$3" size="$4"
    local tap="${5:-}"
    local tag="${kernel}_${version}_${threads}t_${size}"
    [ -n "$tap" ] && tag="${tag}_${tap}"
    local perf_tmp="$RAW/${tag}.perf"
    local time_tmp="$RAW/${tag}.time"

    perf stat -x ";" -r "$REPS" -e "$EVENTS" \
        -o "$perf_tmp" \
        $BENCH "$kernel" "$version" "$threads" "$size" ${tap:+"$tap"} \
        >> "$time_tmp" 2>/dev/null

    local cycles instr cache_ref cache_miss branch_instr branch_miss
    cycles=$(cat "$perf_tmp" | grep -w ';cycles' | awk -F';' '{print $1}')
    instr=$(cat "$perf_tmp" | grep -w ';instructions' | awk -F';' '{print $1}')
    cache_ref=$(cat "$perf_tmp" | grep -w ';cache-references' | awk -F';' '{print $1}')
    cache_miss=$(cat "$perf_tmp" | grep -w ';cache-misses' | awk -F';' '{print $1}')
    branch_instr=$(cat "$perf_tmp" | grep -w ';branch-instructions' | awk -F';' '{print $1}')
    branch_miss=$(cat "$perf_tmp" | grep -w ';branch-misses' | awk -F';' '{print $1}')

    read time_min time_max time_mean < <(
    awk -F';' '
    {
        v = $NF;
        sum += v;
        if (NR == 1 || v < min) min = v;
        if (NR == 1 || v > max) max = v;
    }
    END {
        print min, max, sum/NR;
    }' "$time_tmp"
    )

    echo "$kernel;$version;$threads;$size;${tap};$time_min;$time_max;$time_mean;$cycles;$instr;$cache_ref;$cache_miss;$branch_instr;$branch_miss">> "$DATA_CSV"
}

# ================================================================== #
echo "================================================"
echo " TFG Benchmark — $(date)"
echo " Repeticiones: $REPS"
echo " Salida: $OUTDIR"
echo "================================================"

# ================================================================== #
echo && echo "[DOT] $(date)"
for n in 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 1048576 2097152 4194304 8388608 16777216; do
    run dot seq  1 "$n"
    run dot neon 1 "$n"
    for threads in 2 3 4; do
        run dot omp    "$threads" "$n"
        run dot hybrid "$threads" "$n"
    done
done

# ================================================================== #
echo && echo "[TRIAD] $(date)"
for n in 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 1048576 2097152 4194304 8388608 16777216; do
    run triad seq  1 "$n"
    run triad neon 1 "$n"
    for threads in 2 3 4; do
        run triad omp    "$threads" "$n"
        run triad hybrid "$threads" "$n"
    done
done

# ================================================================== #
echo && echo "[MATMUL] $(date)"
for N in 32 64 128 256 512 1024; do
    run matmul seq  1 "$N"
    run matmul neon 1 "$N"
    for threads in 2 3 4; do
        run matmul omp    "$threads" "$N"
        run matmul hybrid "$threads" "$N"
    done
done

# ================================================================== #
echo && echo "[CONV2D] $(date)"
for res in 64 96 128 192 256 384 512 768 1024 1536 2048; do
    run conv2d seq  1 "$res"
    run conv2d neon 1 "$res"
    for threads in 2 3 4; do
        run conv2d omp    "$threads" "$res"
        run conv2d hybrid "$threads" "$res"
    done
done

# ================================================================== #
echo
echo "================================================"
echo " Completado. Resultados en: $OUTDIR"
echo "================================================"