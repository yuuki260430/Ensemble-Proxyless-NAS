#!/bin/bash
# Re-run of the Exp10 fine-tuning (100 epochs, init_lr 0.02, seed 0, same run.config / init as Exp10/main_queue.sh)
# for 4 archs, saving the weights every 10 epochs (cifar10_run_exp.py --snapshot_every 10), to measure how the path
# CKA changes during fine-tuning. Writes to Exp10/snap/<exp>/<arch>; Exp10/main is not touched.
# Archs: even6_min76/arch_02 and near_front/arch_05 (the pilot archs; last layer op 0 / 1), near_front/arch_02 (op 0)
# and near_front/arch_01 (op 1): 2 pairs with the same last layer, 4 with different ones.
# 2 jobs at a time on one GPU (as main_queue.sh). usage (from the repo root): bash search/snap_queue.sh exp9
cd "$(dirname "$0")/.."
ROOT=$(pwd)
S=${1:?exp8 or exp9}
ARCHS=(even6_min76_arch_02 near_front_arch_05 near_front_arch_02 near_front_arch_01)
run() {
  local A=$1 d=Exp10/snap/$S/$1
  if [ -f $d/output ]; then echo "$(date '+%m-%d %H:%M') skip $d"; return 0; fi
  mkdir -p $d
  cp Exp10/init/$S/$A/init Exp10/init/$S/$A/net.config Exp10/init/$S/$A/inherited.json $d/
  cmp Exp10/init/$S/$A/init Exp10/main/$S/$A/init || { echo "init differs from Exp10/main/$S/$A"; return 1; }
  cp Exp10/main/$S/$A/run.config $d/run.config
  echo "$(date '+%m-%d %H:%M') start $d"
  (cd search && uv run python cifar10_run_exp.py --path $ROOT/$d --train --gpu 0 --manual_seed 0 --snapshot_every 10) \
    > $d/train.log 2>&1
  echo "$(date '+%m-%d %H:%M') end $d exit=$? $(grep -o '"test_acc1": "[0-9.]*"' $d/output 2>/dev/null)"
}
run ${ARCHS[0]} & sleep 30; run ${ARCHS[1]} & wait
run ${ARCHS[2]} & sleep 30; run ${ARCHS[3]} & wait
echo "$(date '+%m-%d %H:%M') all done"
