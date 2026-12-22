#!/usr/bin/env bash
# NVMe + page-cache characterization: fio direct I/O and mmap/GPU paths.
#   ./storage.sh <config-label> [size-GiB]
# Writes a test file under ../io/ (never touches other data), then reads it.
# Needs the salmon-engine-fio:local image:
#   printf 'FROM ubuntu:24.04\nRUN apt-get update && apt-get install -y fio && rm -rf /var/lib/apt/lists/*\n' \
#     | sudo docker build -t salmon-engine-fio:local -
set -u
cd "$(dirname "$0")"
CFG=${1:?config label}
SZ=${2:-16}
OUT=results/$CFG
IO=$(realpath ..)/io
F=$IO/testfile
mkdir -p "$OUT" "$IO"
TK=$(ls -d /usr/local/cuda-13.0 >/dev/null 2>&1 && echo 13.0 || echo 13.5)
# fio is not installed on the host (stock DGX OS); run it from a throwaway
# container that bind-mounts only the io/ directory.
FIO=${FIO:-"sudo docker run --rm --name salmon-engine-fio -v $IO:$IO salmon-engine-fio:local fio"}

if [ ! -f "$F" ] || [ "$(stat -c %s "$F")" -ne $((SZ << 30)) ]; then
  echo "creating $SZ GiB test file"
  $FIO --name=prep --filename="$F" --rw=write --bs=8M --size=${SZ}G --direct=1 \
      --ioengine=libaio --iodepth=8 --refill_buffers --output-format=terse > /dev/null
fi

fiorun() {  # fiorun <name> fio-args...
  local name=$1; shift
  echo "[$(date +%T)] fio $name"
  sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches'
  $FIO --name="$name" --filename="$F" --direct=1 --ioengine=libaio --runtime=20 \
      --time_based --group_reporting --output-format=json "$@" > "$OUT/fio_$name.json"
}
fiorun seqread_1M_qd32   --rw=read     --bs=1M  --iodepth=32 --numjobs=1
fiorun seqread_8M_qd8x4  --rw=read     --bs=8M  --iodepth=8  --numjobs=4 --offset_increment=4G --size=4G
fiorun randread_4k_qd32x4 --rw=randread --bs=4k --iodepth=32 --numjobs=4
fiorun randread_64k_qd16x4 --rw=randread --bs=64k --iodepth=16 --numjobs=4
fiorun randread_4k_qd1   --rw=randread --bs=4k  --iodepth=1  --numjobs=1
fiorun seqwrite_1M_qd32  --rw=write    --bs=1M  --iodepth=32 --numjobs=1 --runtime=10

echo "[$(date +%T)] mmapio"
timeout 1800 ./build/$TK/mmapio "$F" > "$OUT/mmapio.txt" 2> "$OUT/mmapio.err"

python3 - "$OUT" <<'EOF'
import json, glob, os, sys
out = sys.argv[1]
with open(os.path.join(out, "fio.txt"), "w") as f:
    for p in sorted(glob.glob(os.path.join(out, "fio_*.json"))):
        j = json.load(open(p))["jobs"][0]
        name = os.path.basename(p)[4:-5]
        for d in ("read", "write"):
            if j[d]["io_bytes"]:
                bw = j[d]["bw_bytes"] / 1e9
                iops = j[d]["iops"]
                lat = j[d]["clat_ns"]["percentile"].get("50.000000", 0) / 1e3
                f.write(f"RESULT\tfio\t{name}\t{d}_GBps\t{bw:.4g}\t{bw:.4g}\t{bw:.4g}\tGB/s\t1\n")
                f.write(f"RESULT\tfio\t{name}\t{d}_kIOPS\t{iops/1e3:.4g}\t{iops/1e3:.4g}\t{iops/1e3:.4g}\tkIOPS\t1\n")
                f.write(f"RESULT\tfio\t{name}\t{d}_p50_lat_us\t{lat:.4g}\t{lat:.4g}\t{lat:.4g}\tus\t1\n")
EOF
echo "[$(date +%T)] storage done"
