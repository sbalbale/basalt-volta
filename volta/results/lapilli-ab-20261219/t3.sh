#!/bin/bash
# task 3: draft-vocab subset (default) vs whole vocabulary (--draft-vocab wv.bin), interleaved
B=${BASALT_DIR:-.}/bin/basalt.lap; while ! grep -q ABDONE ab.log; do sleep 30; done
for r in 1 2; do
  GPU_PRIO=low ${LAB:-/tmp/basalt-volta-lab}/gpu_run.sh ./lapsess.sh t3sub$r $B "" "" draft
  GPU_PRIO=low ${LAB:-/tmp/basalt-volta-lab}/gpu_run.sh ./lapsess.sh t3wv$r $B "" "--draft-vocab ${LAB:-/tmp/basalt-volta-lab}/lap/wv.bin" draft
done
echo T3DONE
