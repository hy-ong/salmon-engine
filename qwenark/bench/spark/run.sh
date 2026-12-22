#!/usr/bin/env bash
# Run the GB10 characterization suite for one driver/kernel configuration.
#   ./run.sh <config-label> <quick|full|key|codegen>
# Results: results/<config-label>/<bench>.<toolkit>.txt (RESULT lines) + env.
# Benchmarks run strictly one at a time; each refuses allocations that would
# leave < 24 GB available (see common.cuh).
set -u
cd "$(dirname "$0")"
CFG=${1:?config label}
MODE=${2:?quick|full|key}
OUT=results/$CFG
mkdir -p "$OUT"

TKS=()
for tk in 13.0 13.5; do [ -x /usr/local/cuda-$tk/bin/nvcc ] && TKS+=("$tk"); done

{
  date -Is; uname -srvmo; sed -E 's/UUID=[0-9a-fA-F-]+/UUID=<redacted>/g' /proc/cmdline
  nvidia-smi --query-gpu=driver_version,vbios_version --format=csv
  cat /proc/driver/nvidia/version 2>/dev/null
  for tk in "${TKS[@]}"; do /usr/local/cuda-$tk/bin/nvcc --version | tail -2; done
  dpkg -l | grep -E 'nvidia-driver|linux-image-[0-9]|cuda-toolkit-1|libcublas' | awk '{print $2, $3}'
} > "$OUT/env.txt" 2>&1

for tk in "${TKS[@]}"; do
  make -s -j8 TK=$tk > "$OUT/build.$tk.log" 2>&1 || { echo "build $tk failed"; cat "$OUT/build.$tk.log"; }
done

run() {  # run <name> <timeout-s> cmd...
  local name=$1 to=$2; shift 2
  echo "[$(date +%T)] $name"
  free -g | awk -v n="$name" 'NR==2{print strftime("%T"), n, "used="$3"G avail="$7"G"}' >> "$OUT/free.log"
  timeout "$to" "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
  local rc=$?
  [ $rc -ne 0 ] && echo "  rc=$rc (see $OUT/$name.err)"
  sleep 2
}

smi_log() {  # smi_log <file> : background 1 Hz power/clock/thermal log
  nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active,utilization.gpu \
    --format=csv,nounits -lms 1000 > "$1" 2>&1 &
  echo $!
}

sustained() {  # sustained <tk> <mode> <seconds>
  local pid
  pid=$(smi_log "$OUT/smi.sustained_$2.$1.csv")
  run "sustained_$2.$1" $(( $3 + 120 )) env MODE=$2 DURATION=$3 ./build/$1/sustained
  kill "$pid" 2>/dev/null
}

TK0=${TKS[0]}
case $MODE in
  quick)
    export QUICK=1
    run info.$TK0 60 ./build/$TK0/info
    for a in sm121 sm121a sm121f; do run compute_$a.$TK0 600 ./build/$TK0/compute_$a; done
    run membw.$TK0 1800 ./build/$TK0/membw
    run launch.$TK0 600 ./build/$TK0/launch
    for s in spin block; do run launch_$s.$TK0 300 env SCHED=$s LAT_ONLY=1 ./build/$TK0/launch; done
    run pingpong.$TK0 120 ./build/$TK0/pingpong
    run matvec.$TK0 900 ./build/$TK0/matvec
    run reduce.$TK0 300 ./build/$TK0/reduce
    run cublaslt.$TK0 900 ./build/$TK0/cublaslt
    run cpubw 600 env OMP_PROC_BIND=close ./build/cpubw 1
    sustained $TK0 mma 120
    ;;
  full)
    for tk in "${TKS[@]}"; do
      run info.$tk 60 ./build/$tk/info
      for a in sm121 sm121a sm121f; do run compute_$a.$tk 600 ./build/$tk/compute_$a; done
      run launch.$tk 900 ./build/$tk/launch
      for s in spin yield block; do run launch_$s.$tk 300 env SCHED=$s LAT_ONLY=1 ./build/$tk/launch; done
      run pingpong.$tk 120 ./build/$tk/pingpong
      run matvec.$tk 1800 ./build/$tk/matvec
      run matvec_sm121a.$tk 1800 ./build/$tk/matvec_sm121a
      run reduce.$tk 600 ./build/$tk/reduce
      run cublaslt.$tk 1800 ./build/$tk/cublaslt
      run membw_codegen.$tk 1800 ./build/$tk/membw width,occ,onchip,pass,gather
    done
    run membw.$TK0 7200 ./build/$TK0/membw chase,memcpy,sweep
    for c in 5 15 0; do
      # single-core runs pinned to an X925 (5, 15) and an A725 (0) core
      run cpubw_core$c 900 env OMP_NUM_THREADS=1 CPU_TAG=$c taskset -c $c ./build/cpubw 4
    done
    run cpubw 900 env OMP_PROC_BIND=spread ./build/cpubw 4
    sustained $TK0 mma 600
    sustained $TK0 mem 180
    ;;
  codegen)
    # toolkit comparison (e.g. CUDA 13.5 inside a container, see container.sh)
    for tk in "${TKS[@]}"; do
      run info.$tk 60 ./build/$tk/info
      for a in sm121 sm121a sm121f; do run compute_$a.$tk 600 ./build/$tk/compute_$a; done
      run launch.$tk 900 ./build/$tk/launch
      run pingpong.$tk 120 ./build/$tk/pingpong
      run matvec.$tk 1800 ./build/$tk/matvec
      run matvec_sm121a.$tk 1800 ./build/$tk/matvec_sm121a
      run reduce.$tk 600 ./build/$tk/reduce
      run cublaslt.$tk 1800 ./build/$tk/cublaslt
      run membw_codegen.$tk 1800 ./build/$tk/membw width,occ,onchip,pass,gather
    done
    ;;
  key)
    for tk in "${TKS[@]}"; do
      run info.$tk 60 ./build/$tk/info
      run compute_sm121f.$tk 600 ./build/$tk/compute_sm121f
      run launch.$tk 900 ./build/$tk/launch
      run pingpong.$tk 120 ./build/$tk/pingpong
      run matvec.$tk 1800 ./build/$tk/matvec
      run cublaslt.$tk 1800 ./build/$tk/cublaslt
    done
    run membw.$TK0 3600 env QUICK=1 ./build/$TK0/membw
    run membw_codegen.$TK0 1800 ./build/$TK0/membw width,occ,pass,gather
    sustained $TK0 mma 600
    ;;
esac
echo "[$(date +%T)] done $CFG $MODE"
