#!/bin/bash
# Train, or continue, one LR-test run that branches off the shared epoch 1.  Resumable: if the run already has
# epoch_N.bin on Drive it continues from the latest one (finetune.py --init-from), so after a Colab reset just launch
# it again.  Otherwise it starts at epoch 2 from $INIT0 (default lr_4x/epoch_1.bin: every LR arm's epoch 1 is the
# same -- backbone frozen, same head LR, same seed).  Waits while any other finetune.py runs (one GPU job at a time).
#
#   D=<Drive .../Data>  NAME=lr_8x LR=4e-5  bash run_arm.sh        # the 8x arm (the defaults)
#   D=...  NAME=lr_4x LR=2e-5  bash run_arm.sh                     # finish lr_4x after a reset (from its epoch_2.bin)
# Needs /content/ft_data/dataset_v5_{train,dev}.npz (re-copy from Drive after a reset).
# Out: $D/finetune_runs/$NAME/ (train.log appended, history.json, epoch_*.bin, best.bin); summary in lr_test.log.
set -u
REPO=${REPO:-/content/MotDev_Korea_db}
NAME=${NAME:-lr_8x}
LR=${LR:-4e-5}
EPOCHS=${EPOCHS:-3}
O=$D/finetune_runs
T=/content/ft_data/dataset_v5_train.npz
V=/content/ft_data/dataset_v5_dev.npz
LOG=$O/lr_test.log
LOCK=/content/$NAME.lock             # local disk: a Colab reset clears it, so a dead runtime can't leave it stuck
if [ -f $O/$NAME/epoch_$EPOCHS.bin ]; then echo "$NAME already done"; exit 0; fi
if ! mkdir $LOCK 2>/dev/null; then echo "$NAME already queued or running on this runtime ($LOCK)"; exit 1; fi
trap 'rmdir $LOCK' EXIT
for f in $T $V; do [ -f $f ] || { echo "missing $f (copy it from Drive first)"; exit 1; }; done
last=$(ls $O/$NAME/epoch_*.bin 2>/dev/null | sed 's/.*epoch_\([0-9]*\)\.bin/\1/' | sort -n | tail -1)
INIT=${last:+$O/$NAME/epoch_$last.bin}
INIT=${INIT:-${INIT0:-$O/lr_4x/epoch_1.bin}}
[ -f $INIT ] || { echo "missing $INIT"; exit 1; }
echo "$NAME: queued $(date +%H:%M) (from $INIT), waiting while another finetune.py runs" | tee -a $LOG
while pgrep -f "training/finetune.py" > /dev/null; do sleep 60; done
mkdir -p $O/$NAME
echo "$NAME: started $(date +%H:%M) from $INIT  gpu free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)" | tee -a $LOG
python $REPO/training/finetune.py --train $T --dev $V --out $O/$NAME --epochs $EPOCHS --seed 0 \
    --init-from $INIT --lr-backbone $LR --workers 1 >> $O/$NAME/train.log 2>&1
rc=$?
echo "$NAME: finished $(date +%H:%M) exit $rc" | tee -a $LOG
grep -a "starting point\|== epoch" $O/$NAME/train.log | tee -a $LOG
[ $rc -eq 0 ] && touch $O/${NAME}_done.txt
