#!/bin/sh
# kill basalt if the container gets within 1.5 GB of its cap
while pgrep -x basalt >/dev/null; do a=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo); [ "$a" -lt 1500 ] && { echo "$(date +%T) MemAvailable ${a} MiB - killing basalt" >> /tmp/memguard.log; pkill -9 -x basalt; }; sleep 1; done
