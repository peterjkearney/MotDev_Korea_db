"""Prepare the Colab run that gives the mesh arms for grading: base MotionBERT-Mesh (step 4) and a refined formulation.

Writes to {GRADING_ROOT}/colab/:
    grading_{tasks}.json     run_korea.py --subset file: every rep of the tasks that is usable in the GT3D build
    run_grading_mesh.sh      the Colab job (Drive paths at the top; launch lines in its header)
    upload_list.txt          the GT3D subject folders the run needs on Drive

    python grading/prep_colab.py --tasks B2 B4 [--config C19]
"""
import argparse
import json
import os

import numpy as np

import data as D

SCRIPT = r'''#!/bin/bash
# Mesh arms for movement grading: @NREPS@ reps (@TASKS@) of @NSUBJ@ set-@SETS@ children, all three cameras.
# Base MotionBERT-Mesh skeleton (step 4) and @CONFIG@, with the released checkpoint; optionally again with a fine-tuned one.
#
# Launch from a notebook, each on its own line (never chained with && or after a cd):
# To stop it:  !pkill -f "run_grading_mes[h]"   !pkill -f "run_korea.p[y]"   !pkill -f "pipeline/step_[0-9]"   !pkill -f "sleep 900"
#   !pgrep -fa run_grading_mesh || echo "not running"            # check first: do not start it twice
#   !setsid nohup bash "<Drive folder>/run_grading_mesh.sh" < /dev/null > /content/grading_mesh.log 2>&1 &
#   !grep -a "^#####\|min\]\|FAILED\|projected\|saved" /content/grading_mesh.log | tail -20
#   !nvidia-smi                                                   # GPU busy during step_2a and (if cuda won) step_4b
#
# The work is done on the VM's own disk ($WORK) -- thousands of small files are slow on Drive -- and the whole tree
# is saved to Drive as one tar after every stage and every 15 min during @CONFIG@.  After a disconnect, launch it
# again: it restores the tar and every step skips what is done.
# Runtime: step_1 to step_4 a few minutes on a GPU (one process and one model load per step, MotionBERT batched).
# @CONFIG@ (step_4b) is the long part and has not been timed on Colab: the script times one rep on cuda and on cpu,
# takes the faster, and prints the projected hours before it starts.
#
# On Drive beforehand:
#   $DRIVE_GT3D  the @GT3D@ folders listed in upload_list.txt (@NSUBJ@ children; every rep of each child is laid
#                out, because step_2c fits a child's shape from all of that child's reps)
#   $MODELS_DIR  the repo's git-ignored models/ folder (smpl_kid_template.npy, openpose_regressor*.npz)
#   $MB_DIR      MotionBERT with checkpoint/mesh/FT_MB_release_MB_ft_pw3d and data/mesh
#   $RUNS        grading_@TAG@.json; the saved trees and the results come back here
set -eo pipefail
DRIVE_GT3D="/content/drive/MyDrive/MotorDevelopment/Data/Korea/@SET0@/@GT3D@"
export MB_DIR="/content/drive/MyDrive/MotorDevelopment/MotionBERT"
export MODELS_DIR="/content/drive/MyDrive/MotorDevelopment/models"
RUNS="/content/drive/MyDrive/MotorDevelopment/MovementGrading"
REPO=${REPO:-/content/MotDev_Korea_db}   # the repo checkout (the GitHub repo name)
[ -d $REPO/pipeline ] || { echo "no repo at $REPO -- clone it there or set REPO"; exit 1; }
FT_CKPT=""                            # e.g. .../finetune_runs/v5_kept/best.bin ; empty = skip the fine-tuned run
BATCH=1024                            # step_2a windows per forward pass; lower it if the GPU runs out of memory
DEVICE=""                             # step_4b: cuda | cpu ; empty = time one rep on each and take the faster
SHARDS=$(nproc)                       # step_4b processes side by side (one per CPU core)
WORK=/content/grading_work            # local disk

exec 9> /content/grading_mesh.lock
flock -n 9 || { echo "run_grading_mesh.sh is already running"; exit 1; }
[ -f "$RUNS/grading_@TAG@.json" ] || { echo "no grading_@TAG@.json in $RUNS"; exit 1; }
mkdir -p $WORK
cp "$RUNS/grading_@TAG@.json" $WORK/
SUBSET=$WORK/grading_@TAG@.json
GT3D=$WORK/@GT3D@
if [ ! -d $GT3D ]; then                # inputs to local disk, once per VM
  rm -rf $GT3D.part; cp -r "$DRIVE_GT3D" $GT3D.part; mv $GT3D.part $GT3D
fi
N_CAMS=$(python3 -c "import json; print(3 * sum(len(v) for v in json.load(open('$SUBSET'))['trials'].values()))")
cd $REPO/pipeline

save() {      # $1 = run name: the tree as one tar on Drive (tar's 'file changed as we read it' is fine mid-run)
  tar cf "$RUNS/$1.tar.part" -C $WORK --exclude='*.tmp' $1 || [ $? -le 1 ]
  mv "$RUNS/$1.tar.part" "$RUNS/$1.tar"; echo "saved $1 -> $RUNS/$1.tar ($(du -h "$RUNS/$1.tar" | cut -f1))"
}
restore() {   # $1 = run name: after a new VM, pick up where the last save left off
  if [ ! -d $WORK/$1 ] && [ -f "$RUNS/$1.tar" ]; then echo "restoring $1 from Drive"; tar xf "$RUNS/$1.tar" -C $WORK; fi
}
stage() {     # run_korea.py on the subset, in the current BIOCV_OUT
  python3 datasets/korea/run_korea.py --gt3d $GT3D --subset $SUBSET "$@" 2>&1 | tee -a $BIOCV_OUT/run.log
}
pick_device() {   # one rep (3 cameras) of @CONFIG@ on each device, in a scratch copy; solver seconds only, not start-up
  [ -n "$DEVICE" ] && return 0
  if ! python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then DEVICE=cpu; return 0; fi
  read U A < <(python3 -c "import json; t = json.load(open('$SUBSET'))['trials']; u = sorted(t)[0]; print(u, t[u][0])")
  for d in cuda cpu; do
    B=$WORK/bench_$d; rm -rf $B; mkdir -p $B/$U
    cp $BIOCV_OUT/*.npz $B/; find $BIOCV_OUT/$U -maxdepth 1 -type f -exec cp {} $B/$U/ \;; cp -r $BIOCV_OUT/$U/$A $B/$U/
    rm -rf $B/$U/$A/Analysis/PnP/openpose/@CONFIG@          # on a resumed run the rep is already done: time it afresh
    BIOCV_OUT=$B python3 step_4b_refine.py --user $U --action $A --configs @CONFIG@ --device $d > $B/bench.log 2>&1 || true
    grep -a " ok, \|FAILED" $B/bench.log || true
    n=$(grep -ac " ok, " $B/bench.log || true)
    if [ "$n" -gt 0 ]; then                                  # mean seconds per camera, from the step's own timing
      eval "T_$d=$(grep -a ' ok, ' $B/bench.log | sed 's/.* \([0-9]*\) s$/\1/' | awk -v n=$n '{s += $1} END {print int(s / n + 0.5)}')"
    else
      eval "T_$d=999999"; echo "step_4b bench on $d produced no camera -- see $B/bench.log"
    fi
  done
  if [ $T_cuda -le $T_cpu ]; then DEVICE=cuda; T=$T_cuda; else DEVICE=cpu; T=$T_cpu; fi
  [ $T -lt 999999 ] || { echo "step_4b bench failed on both devices"; exit 1; }
  echo "##### step_4b seconds per camera on one rep: cuda $T_cuda, cpu $T_cpu -> $DEVICE;" \
       "projected $(python3 -c "print(round($T * $N_CAMS / $SHARDS / 3600, 1))") h for all $N_CAMS cameras in $SHARDS processes"
}
refine() {    # $1 = run name: @CONFIG@ in parallel, saved every 15 min, then scoring and tables
  pick_device
  ( exec 9>&-; while sleep 900; do save $1 > /dev/null; done ) & SAVER=$!     # 9>&-: the saver must not hold the run lock
  stage --from step_4b --configs @CONFIG@ --shards $SHARDS --device $DEVICE || true
  kill $SAVER 2> /dev/null || true; wait $SAVER 2> /dev/null || true
  save $1
}

# ---- 1. released checkpoint: step 1 -> step 4 (raw mesh skeleton) -> shapes -> @CONFIG@
BASE=grading_@TAG@_base
restore $BASE
export BIOCV_OUT=$WORK/$BASE
mkdir -p $BIOCV_OUT
echo "##### $BASE: step_1 to step_2c"
stage --until step_2c --batch $BATCH
save $BASE
echo "##### $BASE: @CONFIG@"
refine $BASE

# ---- 2. fine-tuned checkpoint: same 2D, targets and shapes (cloned), MotionBERT side redone
if [ -n "$FT_CKPT" ]; then
  FT=grading_@TAG@_ft
  restore $FT
  if [ ! -d $WORK/$FT ]; then
    cp $SUBSET $WORK/$BASE/                                   # clone_out_dir looks for the subset under --src
    python3 datasets/korea/clone_out_dir.py --src $WORK/$BASE --dst $WORK/$FT --subset grading_@TAG@
  fi
  export BIOCV_OUT=$WORK/$FT
  export MB_MESH_CKPT="$FT_CKPT"
  echo "##### $FT: step_2a to step_4 with $FT_CKPT"
  stage --from step_2a --until step_4 --batch $BATCH
  save $FT
  echo "##### $FT: @CONFIG@"
  refine $FT
fi

# ---- 3. what grading needs back on the Mac: the per-camera skeleton files only (small)
cd $WORK
for run in grading_@TAG@_base grading_@TAG@_ft; do
  [ -d $run ] || continue
  find $run -path '*/Analysis/PnP/openpose/*_pnp.npz' -o -path '*/Analysis/PnP/openpose/@CONFIG@/*_pnp.npz' \
     -o -name 'results_table_tri.csv' -o -name 'configs_summary.txt' | tar czf "$RUNS/$run.pnp.tgz" -T -
  ls -lh "$RUNS/$run.pnp.tgz"
done
echo "##### finished"
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--config", default="C19")
    ap.add_argument("--gt3d", default="GT3D_v5")
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a = ap.parse_args()
    df = D.rep_table(a.root)
    df = df[df.task_id.isin(a.tasks)]
    trials, n = {}, 0
    for r in df.sort_values("stub").itertuples():
        p = os.path.join(a.root, r.set, a.gt3d, r.child, r.stub + ".npz")
        if os.path.exists(p) and bool(np.load(p, allow_pickle=True)["usable"]):
            trials.setdefault(r.child, []).append(r.stub)
            n += 1
    sets = sorted({c[0] for c in trials})
    tag = "".join(a.tasks)
    out = D.COLAB
    os.makedirs(out, exist_ok=True)
    sub = dict(name=f"grading_{tag}",
               criteria=dict(tasks=a.tasks, gt3d=a.gt3d, rule="every rep of the tasks that is usable in the GT3D build",
                             note="includes the test-split children; grading CV leaves them out"),
               trials=trials)
    with open(os.path.join(out, f"grading_{tag}.json"), "w") as f:
        json.dump(sub, f, indent=1)
    with open(os.path.join(out, "run_grading_mesh.sh"), "w") as f:
        script = SCRIPT
        for k, v in dict(NREPS=n, NSUBJ=len(trials), TASKS=" + ".join(a.tasks), SETS="/".join(sets), SET0=sets[0],
                         CONFIG=a.config, GT3D=a.gt3d, TAG=tag).items():
            script = script.replace(f"@{k}@", str(v))
        f.write(script)
    with open(os.path.join(out, "upload_list.txt"), "w") as f:
        f.write("\n".join(f"{c[0]}/{a.gt3d}/{c}" for c in sorted(trials)) + "\n")
    size = sum(os.path.getsize(os.path.join(dp, fn)) for c in trials
               for dp, _, fns in os.walk(os.path.join(a.root, c[0], a.gt3d, c)) for fn in fns)
    print(f"{n} reps of {len(trials)} children (sets {sets}) -> {out}")
    print(f"GT3D to have on Drive: {len(trials)} child folders, {size / 1e6:.0f} MB")
    print("per task:", {t: int((df[df.stub.isin([s for v in trials.values() for s in v])].task_id == t).sum()) for t in a.tasks})


if __name__ == "__main__":
    main()
