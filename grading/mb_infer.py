"""Run a MotionBERT 3D-pose model on every camera of the reps that have triangulated 3D, for the grading arms.

Input per camera is the pipeline's own H36M-17 2D (GT3D npz 'h36m_2d'), missing joints filled as step_2a does;
inference is compare_pose_vs_mesh.run_pose (243-frame windows, flip-averaged).  One file per rep, resumable:

    {GRADING_ROOT}/inference/{name}/{stub}.npz
        P        (3, T, 17, 3)  model output per camera: root-relative, normalised, camera axes (x right, y down, z depth)
        h36m_2d  (3, T, 17, 3)  the 2D it was given (px, confidence)
        X        (T, 17, 3)     triangulated H36M joints, floor frame as (lateral, up, depth) metres  -- the oracle
        valid    (T, 17)        joints the triangulation has
        R_cam_to_floor (3,3,3)  rotation taking camera c's axes to (lateral, up, depth)

    python grading/mb_infer.py --tasks B2 B4 [--model pose] [--name mb_base]
"""
import argparse
import os
import sys

import numpy as np
import torch

import data as D

sys.path.insert(0, os.path.join(D.REPO, "training"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--model", default="pose", help="compare_pose_vs_mesh.POSE_MODELS key")
    ap.add_argument("--name", default="mb_base", help="output folder under {GRADING_ROOT}/inference")
    ap.add_argument("--gt3d", default="GT3D_v5")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a, rest = ap.parse_known_args()
    sys.argv = sys.argv[:1]
    import compare_pose_vs_mesh as C
    torch.set_num_threads(a.threads)
    model, maxlen = C.load_pose(a.model)
    out = os.path.join(D.INFERENCE, a.name)
    os.makedirs(out, exist_ok=True)
    df = D.rep_table(a.root)
    df = df[df.task_id.isin(a.tasks)]
    n = 0
    for r in df.itertuples():
        src = os.path.join(a.root, r.set, a.gt3d, r.child, r.stub + ".npz")
        dst = os.path.join(out, r.stub + ".npz")
        if not os.path.exists(src) or os.path.exists(dst):
            continue
        z = np.load(src, allow_pickle=True)
        if not bool(z["usable"]):
            continue
        h = z["h36m_2d"]
        P = np.stack([C.run_pose(model, maxlen, h[c]) for c in range(3)])
        Rf = z["R_world_to_floor"][[0, 2, 1]]                        # rows reordered: lateral, up, depth
        Rcf = np.stack([Rf @ z["R_world_to_cam"][c].T for c in range(3)])
        X = z["X_h36m_floor"][..., [0, 2, 1]]
        np.savez_compressed(dst + ".tmp.npz", P=P.astype(np.float32), h36m_2d=h.astype(np.float32), X=X.astype(np.float32),
                            valid=z["valid_h36m"] & np.isfinite(X).all(-1), R_cam_to_floor=Rcf)
        os.replace(dst + ".tmp.npz", dst)
        n += 1
        if n % 20 == 0:
            print(f"{n} reps done ({r.stub})", flush=True)
    print(f"finished: {n} new reps in {out}", flush=True)


if __name__ == "__main__":
    main()
