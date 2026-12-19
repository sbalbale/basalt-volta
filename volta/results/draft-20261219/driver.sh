#!/bin/bash
# driver.sh LISTFILE : lines "TAG|MODEL|FLAGS|MODE"; each line one exclusive GPU session
D=${LAB:-/tmp/basalt-volta-lab}/draft
while IFS="|" read -r tag model flags mode; do
  [ -z "$tag" ] && continue; case "$tag" in \#*) continue;; esac
  [ $(date -u +%H%M) -ge 0335 ] && [ $(date -u +%H%M) -lt 0500 ] && { echo "STOP late before $tag"; break; }
  echo ">> queue $tag $(date -u +%T)"
  GPU_PRIO=hi ${LAB:-/tmp/basalt-volta-lab}/gpu_run.sh $D/sess.sh "$tag" "$model" "$flags" "${mode:-full}"
  echo ">> rc=$? $tag $(date -u +%T)"
done < "$1"
