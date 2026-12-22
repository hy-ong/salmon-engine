#!/bin/bash
# ExecStartPre of qwenark-serve.service: wait until QW_HOST is on an interface and MemAvailable >= QW_MIN_AVAIL_GB GiB,
# at most 10 minutes; after that exit 1 and let systemd try again (Restart=always)
for i in $(seq 600); do
  ip=no; ip -4 -o addr show | grep -q " inet ${QW_HOST}/" && ip=yes
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$ip" = yes ] && [ "$avail" -ge "${QW_MIN_AVAIL_GB:-85}" ]; then echo "prestart: ${QW_HOST} up, MemAvailable ${avail} GiB"; exit 0; fi
  [ $((i % 30)) = 1 ] && echo "prestart: waiting (ip ${QW_HOST}: $ip, MemAvailable ${avail} GiB, need ${QW_MIN_AVAIL_GB:-85})"
  sleep 1
done
echo "prestart: gave up after 10 min"; exit 1
