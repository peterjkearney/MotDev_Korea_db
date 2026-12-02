"""Prepare the Colab run that gives the mesh arms for grading: base MotionBERT-Mesh (step 4) and a refined formulation.

Writes to {root}/grading/colab/:
    grading_{tasks}.json     run_korea.py --subset file: every rep of the tasks that is usable in the GT3D build
    run_grading_mesh.sh      the Colab commands (edit the three Drive paths at the top)
    upload_list.txt          the GT3D subject folders the run needs on Drive

    python analysis/grading/prep_colab.py --tasks B2 B4 [--config C19]
"""
import argparse
import json
import os

import numpy as np

import data as D

SCRIPT = r'''#!/bin/bash
# Mesh arms for movement grading: {n_reps} reps ({tasks}) of {n_subj} set-{sets} children, all three cameras.
# Base MotionBERT-Mesh skeleton (step 4) and {config}, with the released checkpoint; optionally again with a fine-tuned one.
# Resumable: run it again after a disconnect (every step skips what is done).
#
# On Drive beforehand:
#   $GT3D        the {gt3d} folders listed in upload_list.txt ({n_subj} children; every rep of each child is laid
#                out, because step_2c fits a child's shape from all of that child's reps)
#   $MODELS_DIR  the repo's git-ignored models/ folder (smpl_kid_template.npy, openpose_regressor*.npz)
#   $MB_DIR      MotionBERT with checkpoint/mesh/FT_MB_release_MB_ft_pw3d and data/mesh
#   $SUBSET      grading_{tag}.json (next to this script)
set -e
export GT3D=/content/drive/MyDrive/EDIT_ME/Korea/{set0}/{gt3d}
export MB_DIR=/content/drive/MyDrive/EDIT_ME/MotionBERT
export MODELS_DIR=/content/drive/MyDrive/EDIT_ME/models
RUNS=/content/drive/MyDrive/EDIT_ME/pipeline_runs          # the two OUT_DIRs are made under here
SUBSET=$RUNS/grading_{tag}.json
REPO=/content/Korea_db                                       # the repo checkout
FT_CKPT=""                                                   # e.g. .../finetune_runs/v5_kept/best.bin ; empty = skip the fine-tuned run

cd $REPO/pipeline

# ---- 1. released checkpoint: step 1 -> step 4 (raw mesh skeleton) -> shapes -> {config}
export BIOCV_OUT=$RUNS/grading_{tag}_base
mkdir -p $BIOCV_OUT
python3 datasets/korea/run_korea.py --gt3d $GT3D --subset $SUBSET --configs {config} 2>&1 | tee -a $BIOCV_OUT/run.log

# ---- 2. fine-tuned checkpoint: same 2D, targets and shapes (cloned), MotionBERT side redone
if [ -n "$FT_CKPT" ]; then
  FT_OUT=$RUNS/grading_{tag}_ft
  if [ ! -d $FT_OUT ]; then
    cp $SUBSET $BIOCV_OUT/                                    # clone_out_dir looks for the subset under --src
    python3 datasets/korea/clone_out_dir.py --src $BIOCV_OUT --dst $FT_OUT --subset grading_{tag}
  fi
  export BIOCV_OUT=$FT_OUT
  export MB_MESH_CKPT=$FT_CKPT
  python3 datasets/korea/run_korea.py --gt3d $GT3D --subset $SUBSET --from step_2a --until step_4 2>&1 | tee -a $FT_OUT/run.log
  python3 datasets/korea/run_korea.py --gt3d $GT3D --subset $SUBSET --from step_4b --configs {config} 2>&1 | tee -a $FT_OUT/run.log
fi

# ---- 3. what grading needs back on the Mac: the per-camera skeleton files only (small)
cd $RUNS
for run in grading_{tag}_base grading_{tag}_ft; do
  [ -d $run ] || continue
  find $run -path '*/Analysis/PnP/openpose/*_pnp.npz' -o -path '*/Analysis/PnP/openpose/{config}/*_pnp.npz' \
     -o -name 'results_table_tri.csv' -o -name 'configs_summary.txt' | tar czf $run.pnp.tgz -T -
  ls -lh $run.pnp.tgz
done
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
    out = os.path.join(a.root, "grading", "colab")
    os.makedirs(out, exist_ok=True)
    sub = dict(name=f"grading_{tag}",
               criteria=dict(tasks=a.tasks, gt3d=a.gt3d, rule="every rep of the tasks that is usable in the GT3D build",
                             note="includes the test-split children; grading CV leaves them out"),
               trials=trials)
    with open(os.path.join(out, f"grading_{tag}.json"), "w") as f:
        json.dump(sub, f, indent=1)
    with open(os.path.join(out, "run_grading_mesh.sh"), "w") as f:
        f.write(SCRIPT.format(n_reps=n, n_subj=len(trials), tasks=" + ".join(a.tasks), sets="/".join(sets), set0=sets[0],
                              config=a.config, gt3d=a.gt3d, tag=tag))
    with open(os.path.join(out, "upload_list.txt"), "w") as f:
        f.write("\n".join(f"{c[0]}/{a.gt3d}/{c}" for c in sorted(trials)) + "\n")
    size = sum(os.path.getsize(os.path.join(dp, fn)) for c in trials
               for dp, _, fns in os.walk(os.path.join(a.root, c[0], a.gt3d, c)) for fn in fns)
    print(f"{n} reps of {len(trials)} children (sets {sets}) -> {out}")
    print(f"GT3D to have on Drive: {len(trials)} child folders, {size / 1e6:.0f} MB")
    print("per task:", {t: int((df[df.stub.isin([s for v in trials.values() for s in v])].task_id == t).sum()) for t in a.tasks})


if __name__ == "__main__":
    main()
