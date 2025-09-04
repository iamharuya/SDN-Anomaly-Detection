#!/usr/bin/env bash
set -euo pipefail
for br in s1 s2 s3; do
  sudo ovs-vsctl set bridge "$br" protocols=OpenFlow13 || true
done
