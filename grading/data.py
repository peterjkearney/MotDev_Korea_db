"""Per-task 2D sequences and labels for movement grading.

One cache file per task ({GRADING_ROOT}/cache/seq2d_{task}.npz) holding, for every rep in rep_review_v5.csv,
the child's OpenPose BODY_25 track in each camera, untrimmed (grading needs no sync).

The child's track comes from Aligned_v5 (align_cameras.py's cross-camera choice) where that file
exists; for reps that failed sync it falls back to each camera's longest track (source = 'longest').

    python grading/data.py --tasks B2 B4
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "korea_gt"))

# Inputs (read only): the Korea data set -- rep_review_v5.csv, {set}/Aligned_v5, {set}/GT3D_v5, raw JSONs.
KOREA_ROOT = os.environ.get("KOREA_ROOT", "/Volumes/Sandisk_SSD/MotorDevelopment/Korea")
# Outputs: everything the grading work writes, apart from the Korea data and the retraining runs.
GRADING_ROOT = os.environ.get("GRADING_ROOT", os.path.join(os.path.dirname(KOREA_ROOT), "MovementGrading"))
CACHE = os.path.join(GRADING_ROOT, "cache")             # seq2d_{task}.npz, seq3d_{task}.npz (rebuilt from Korea on demand)
INFERENCE = os.path.join(GRADING_ROOT, "inference")     # {name}/{stub}.npz: one folder per pose model (mb_base, ...)
RESULTS = os.path.join(GRADING_ROOT, "results")         # score tables and out-of-fold predictions
COLAB = os.path.join(GRADING_ROOT, "colab")             # subset file and job script for the Colab mesh runs
if os.path.isdir(os.path.dirname(GRADING_ROOT)):        # i.e. the drive is mounted
    for _d in (CACHE, INFERENCE, RESULTS, COLAB):
        os.makedirs(_d, exist_ok=True)
LABELS = ["Bad", "Good", "Perfect"]


def rep_table(root=KOREA_ROOT):
    df = pd.read_csv(os.path.join(root, "rep_review_v5.csv"))
    df["y"] = df.label.map({l: i for i, l in enumerate(LABELS)})
    df["task_id"] = df.set + df.action.astype(str)
    sp = json.load(open(os.path.join(REPO, "pipeline", "datasets", "korea", "splits.json")))
    df["split"] = df.child.map({c: k for k in ("train", "dev", "test") for c in sp[k]}).fillna("none")
    return df


def _from_aligned(path):
    z = np.load(path, allow_pickle=True)
    return ([z[f"raw_xy{c}"].astype(np.float32) for c in (1, 2, 3)],
            [z[f"raw_score{c}"].astype(np.float32) for c in (1, 2, 3)],
            [z[f"tracks_xy{c}"].shape[0] for c in (1, 2, 3)])


def _from_raw(json_dir, stub):
    import align_cameras as ac
    people, _ = ac.load_rep(json_dir, stub)
    xys, scs, nt = [], [], []
    for frames in people:
        cands, _ = ac.candidate_tracks(frames)
        if not cands:                                   # nobody tracked for 30+ frames
            cands = [ac.first_listed(frames)]
        xys.append(cands[0][0].astype(np.float32))
        scs.append(cands[0][1].astype(np.float32))
        nt.append(len(cands))
    return xys, scs, nt


def build(task, root=KOREA_ROOT):
    df = rep_table(root)
    df = df[df.task_id == task].reset_index(drop=True)
    out, meta = {}, []
    for i, r in df.iterrows():
        aligned = os.path.join(root, r.set, "Aligned_v5", r.stub + ".npz")
        try:
            if os.path.exists(aligned):
                xys, scs, nt = _from_aligned(aligned)
                source = "aligned"
            else:
                xys, scs, nt = _from_raw(os.path.join(root, r.set), r.stub)
                source = "longest"
        except Exception as e:
            print(f"  {r.stub}: skipped ({e!r})")
            continue
        for c in range(3):
            out[f"{r.stub}/xy{c + 1}"] = xys[c]
            out[f"{r.stub}/score{c + 1}"] = scs[c]
        meta.append(dict(stub=r.stub, child=r.child, rep=int(r.rep), label=r.label, y=int(r.y), split=r.split,
                         has3d=r.stage_failed == "usable", source=source,
                         n_tracks1=nt[0], n_tracks2=nt[1], n_tracks3=nt[2]))
    path = os.path.join(CACHE, f"seq2d_{task}.npz")
    np.savez_compressed(path, meta=json.dumps(meta), **out)
    m = pd.DataFrame(meta)
    print(f"{task}: {len(m)}/{len(df)} reps -> {path}; source {m.source.value_counts().to_dict()}")
    return path


def build3d(task, root=KOREA_ROOT, gt3d="GT3D_v5"):
    """Cache the triangulated 3D (the oracle) of every usable rep of a task, with camera 1's 2D on the same frames.

    X: BODY_25 in the floor frame reordered to (lateral, up, depth) metres; lateral = camera 1's image x.
    """
    df = rep_table(root)
    df = df[df.task_id == task].reset_index(drop=True)
    out, meta = {}, []
    for r in df.itertuples():
        path = os.path.join(root, r.set, gt3d, r.child, r.stub + ".npz")
        if not os.path.exists(path):
            continue
        z = np.load(path, allow_pickle=True)
        if not bool(z["usable"]):
            continue
        Rc, tc = z["R_world_to_cam"][0], z["t_world_to_cam"][0]
        Xf = ((z["X_body25_cam"][0] - tc) @ Rc - z["floor_origin"]) @ z["R_world_to_floor"].T   # x lateral, y depth, z up
        out[f"{r.stub}/X"] = Xf[..., [0, 2, 1]].astype(np.float32)
        out[f"{r.stub}/valid"] = z["valid_body25"] & np.isfinite(Xf).all(-1)
        out[f"{r.stub}/xy"] = z["xy_openpose_1080"][0]
        out[f"{r.stub}/conf"] = z["conf_openpose"][0]
        out[f"{r.stub}/xy_all"] = z["xy_openpose_1080"]         # (3, T, 25, 2), the three cameras on the same frames
        out[f"{r.stub}/conf_all"] = z["conf_openpose"]
        # each camera's image-x axis on the floor plane, as (lateral, depth) of X -- its viewing direction about vertical
        ax = z["R_world_to_cam"][:, 0, :] @ z["R_world_to_floor"].T
        lat = ax[:, [0, 1]]
        out[f"{r.stub}/cam_lateral"] = (lat / np.linalg.norm(lat, axis=1, keepdims=True)).astype(np.float32)
        meta.append(dict(stub=r.stub, child=r.child, rep=int(r.rep), label=r.label, y=int(r.y), split=r.split))
    path = os.path.join(CACHE, f"seq3d_{task}.npz")
    np.savez_compressed(path, meta=json.dumps(meta), **out)
    print(f"{task}: {len(meta)}/{len(df)} reps with triangulated 3D -> {path}")
    return path


def load3d(task, root=KOREA_ROOT):
    """(meta DataFrame, {stub: dict(X, valid, xy, conf)})."""
    path = os.path.join(CACHE, f"seq3d_{task}.npz")
    if not os.path.exists(path):
        build3d(task, root)
    z = np.load(path, allow_pickle=True)
    meta = pd.DataFrame(json.loads(str(z["meta"])))
    return meta, {s: {k: z[f"{s}/{k}"] for k in ("X", "valid", "xy", "conf", "xy_all", "conf_all", "cam_lateral")
                  if f"{s}/{k}" in z} for s in meta.stub}


def load(task, root=KOREA_ROOT):
    """(meta DataFrame, {stub: {cam: (xy (T,25,2), score (T,25))}})."""
    path = os.path.join(CACHE, f"seq2d_{task}.npz")
    if not os.path.exists(path):
        build(task, root)
    z = np.load(path, allow_pickle=True)
    meta = pd.DataFrame(json.loads(str(z["meta"])))
    seqs = {s: {c: (z[f"{s}/xy{c}"], z[f"{s}/score{c}"]) for c in (1, 2, 3)} for s in meta.stub}
    return meta, seqs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--root", default=KOREA_ROOT)
    a = ap.parse_args()
    for t in a.tasks:
        build(t, a.root)
