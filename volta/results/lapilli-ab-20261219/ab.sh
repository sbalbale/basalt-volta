#!/bin/bash
# task 1 / 2 A/B on basalt.lap: env arms, interleaved; after t3.sh
cd ${LAB:-/tmp/basalt-volta-lab}/lap
B=${BASALT_DIR:-.}/bin/basalt.lap
GPU_PRIO=low ${LAB:-/tmp/basalt-volta-lab}/gpu_run.sh ./hgdn 300 > hgdn.out 2>&1
export REPS=2
run() { GPU_PRIO=low ${LAB:-/tmp/basalt-volta-lab}/gpu_run.sh ./lapsess.sh $1 $B "$2" "" greedy,decode,multi,draft; }
run ab-on1 ""
run ab-base1 "BASALT_VOLTA_LDCS=0 BASALT_VOLTA_GDN_TREES=1"
run ab-ldcs0-1 "BASALT_VOLTA_LDCS=0"
run ab-trees1 "BASALT_VOLTA_GDN_TREES=1"
run ab-base2 "BASALT_VOLTA_LDCS=0 BASALT_VOLTA_GDN_TREES=1"
run ab-on2 ""
run ab-trees2 "BASALT_VOLTA_GDN_TREES=1"
run ab-ldcs0-2 "BASALT_VOLTA_LDCS=0"
echo ABDONE
