#!/bin/bash
# Learning-rate test on Colab: v5 train (gated + kept), seed 0, 3 epochs, backbone LR 1x / 2x / 4x (head LR fixed).
# The 1x run is the control (same code and GPU as the others).  Runs start side by side while the GPU has memory for
# another one (a training batch of 32 clips is small for a Colab GPU); the rest wait for a free slot.
#
#   D=<Drive .../Data>  MB_DIR=<Drive .../MotionBERT>  bash run_lr_test.sh
# Needs /content/ft_data/dataset_v5_{train,dev}.npz (copied from Drive: local disk is faster than the mount).
# Out: $D/finetune_runs/lr_{1x,2x,4x}/ (train.log, history.json, epoch_*.bin, best.bin); runner log lr_test.log there.
set -u
REPO=${REPO:-/content/MotDev_Korea_db}
O=$D/finetune_runs
T=/content/ft_data/dataset_v5_train.npz
V=/content/ft_data/dataset_v5_dev.npz
EPOCHS=${EPOCHS:-3}
WORKERS=${WORKERS:-$(( $(nproc) >= 8 ? 2 : 1 ))}   # loader workers per DataLoader; runs share the CPUs
declare -A LR=([lr_1x]=5e-6 [lr_2x]=1e-5 [lr_4x]=2e-5)
ORDER="lr_1x lr_2x lr_4x"
LOG=$O/lr_test.log
mkdir -p $O
if ! mkdir $O/lr_test.lock 2>/dev/null; then       # a second launch of this runner would train every run twice
  echo "lr test already running (lock $O/lr_test.lock); remove it only if no finetune.py is running"; exit 1
fi
trap 'rmdir $O/lr_test.lock' EXIT
echo "=== lr test $(date)  gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  cpus: $(nproc)" | tee -a $LOG

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
used_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }

pids=()
per_run=0
for name in $ORDER; do
  if [ -f $O/$name/epoch_$EPOCHS.bin ]; then echo "$name: already done" | tee -a $LOG; continue; fi
  # wait for room: after the first run has settled, start another only if free memory > 1.3x one run's use
  while [ ${#pids[@]} -gt 0 ]; do
    alive=(); for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive+=($p); done; pids=("${alive[@]}")
    [ ${#pids[@]} -eq 0 ] && break
    if [ $per_run -gt 0 ] && [ $(free_mb) -gt $((per_run * 13 / 10)) ]; then break; fi
    sleep 60
  done
  mkdir -p $O/$name
  before=$(used_mb)
  python $REPO/training/finetune.py --train $T --dev $V --out $O/$name --epochs $EPOCHS --seed 0 \
      --lr-backbone ${LR[$name]} --workers $WORKERS > $O/$name/train.log 2>&1 &
  pids+=($!)
  echo "$name: started pid $! (backbone lr ${LR[$name]}) $(date +%H:%M)" | tee -a $LOG
  if [ $per_run -eq 0 ]; then              # measure one run's GPU memory once it is training
    for i in $(seq 1 30); do sleep 20; grep -q "  epoch 1 \[50/" $O/$name/train.log 2>/dev/null && break; done
    per_run=$(( $(used_mb) - before ))
    echo "one run uses ~${per_run} MB GPU memory; free $(free_mb) MB" | tee -a $LOG
  fi
done
wait
echo "=== done $(date)" | tee -a $LOG
for name in $ORDER; do echo "--- $name"; grep -a "== epoch" $O/$name/train.log; done | tee -a $LOG
touch $O/lr_test_done.txt
