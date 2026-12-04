"""Bring a pipeline run's per-camera skeletons into the grading inference layout, so mb_arm.py can score them.

Reads   {GRADING_ROOT}/inference/pipeline/{run}/{child}/{stub}/Analysis/PnP/openpose/[{config}/]{cam}_pnp.npz
        (run_grading_mesh.sh's tarball, extracted) -- H36M-17 joints placed in the camera frame, metres
Writes  {GRADING_ROOT}/inference/{name}/{stub}.npz in mb_infer.py's layout, plus
        Pvalid (3,T)   frames the placement solved
        own_root       True: the skeleton is placed in space, so its own root path is used (MotionBERT's pose
                       lifter has none and borrows the vertical root motion from the 2D)

    python grading/mesh_import.py --run grading_B2B4_base --name mesh_base            # step 4: raw MotionBERT-Mesh
    python grading/mesh_import.py --run grading_B2B4_base --config C19 --name mesh_C19
"""
import argparse
import os

import numpy as np

import data as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder under {GRADING_ROOT}/inference/pipeline")
    ap.add_argument("--config", default=None, help="formulations.py id (step_4b); default step 4's own placement")
    ap.add_argument("--name", required=True, help="output folder under {GRADING_ROOT}/inference")
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--gt3d", default="GT3D_v5")
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a = ap.parse_args()
    src = os.path.join(D.INFERENCE, "pipeline", a.run)
    out = os.path.join(D.INFERENCE, a.name)
    os.makedirs(out, exist_ok=True)
    df = D.rep_table(a.root)
    df = df[df.task_id.isin(a.tasks)]
    n = missing = 0
    for r in df.itertuples():
        d = os.path.join(src, r.child, r.stub, "Analysis", "PnP", "openpose", *([a.config] if a.config else []))
        files = [os.path.join(d, f"{c}_pnp.npz") for c in (1, 2, 3)]
        gt = os.path.join(a.root, r.set, a.gt3d, r.child, r.stub + ".npz")
        if not os.path.exists(gt) or not all(os.path.exists(f) for f in files):
            missing += os.path.isdir(os.path.join(src, r.child, r.stub))
            continue
        dst = os.path.join(out, r.stub + ".npz")
        if os.path.exists(dst):
            continue
        z = np.load(gt, allow_pickle=True)
        h = z["h36m_2d"]
        P = np.stack([np.load(f)["kps_H36M_placed"] for f in files]).astype(np.float32)      # (3, T, 17, 3), NaN = unsolved
        if P.shape[:2] != h.shape[:2]:
            raise ValueError(f"{r.stub}: skeleton {P.shape} vs 2D {h.shape}")
        Pvalid = np.isfinite(P).all((2, 3))
        Rf = z["R_world_to_floor"][[0, 2, 1]]                        # rows reordered: lateral, up, depth
        Rcf = np.stack([Rf @ z["R_world_to_cam"][c].T for c in range(3)])
        X = z["X_h36m_floor"][..., [0, 2, 1]]
        np.savez_compressed(dst + ".tmp.npz", P=np.nan_to_num(P), Pvalid=Pvalid, own_root=True, h36m_2d=h.astype(np.float32),
                            X=X.astype(np.float32), valid=z["valid_h36m"] & np.isfinite(X).all(-1), R_cam_to_floor=Rcf)
        os.replace(dst + ".tmp.npz", dst)
        n += 1
    print(f"{a.name}: {n} new reps -> {out} ({len(os.listdir(out))} in all); {missing} reps in the run lack a camera")


if __name__ == "__main__":
    main()
