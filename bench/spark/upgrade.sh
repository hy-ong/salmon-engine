#!/usr/bin/env bash
# The official DGX OTA update as applied for characterization (full-upgrade
# only; the CUDA 13.5 / fio install that was briefly done here was purged and
# moved into containers, see docs/SPARK.md). Runs detached from the
# ssh session (tailscale itself may be upgraded) via systemd-run; log in
# /var/log/salmon-engine-upgrade-<step>.log.
#   sudo systemd-run --unit=salmon-engine-<step> ./upgrade.sh official
set -eux
export DEBIAN_FRONTEND=noninteractive
APT=(apt-get -y -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold)
case $1 in
  official)
    apt-get update
    "${APT[@]}" full-upgrade
    ;;
esac
dpkg -l | grep -E 'nvidia-driver|linux-modules-nvidia' | awk '{print $1, $2, $3}'
echo UPGRADE_OK
