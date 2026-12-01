"""Grading from a MotionBERT 3D-pose model's output, against 2D and the triangulated oracle.

Same reps (those with triangulated 3D), same H36M joints (head-top dropped), same folds and models for every input:
  2D        the H36M-style 2D of camera c that MotionBERT is given
  MB        MotionBERT's 3D pose from camera c alone (mb_infer.py output), rotated to the floor with the
            camera's calibrated tilt, then turned about the vertical so the child's hip line is lateral
            (body-yaw, from MotionBERT's own hips).  MotionBERT gives no root path, so the root's vertical
            motion comes from the same camera's 2D.
  oracle    the triangulated H36M joints, body-yaw, with vertical root motion only (like-for-like with MB)
Trained on the front camera, or on all three pooled; scored on each camera.

    python analysis/grading/mb_arm.py --tasks B2 B4 [--name mb_base]
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import baselines as B
import data as D
import features as F
from crossview import turn

K = B.K
CAMS = (0, 1, 2)
L = F.H36M
MODELS = {"RF": lambda Xtr, ytr, gtr, Xte, seed: B.fit_predict_rf(Xtr, ytr, gtr, Xte, seed=seed),
          "CNN": lambda Xtr, ytr, gtr, Xte, seed: B.fit_predict_net(Xtr, ytr, Xte, flip=L.flip)}


def body_lateral(X, valid):
    """Median right-to-left hip direction on the floor plane (shoulders if the hips are missing); H36M-17 indices."""
    for l, r in ((4, 1), (11, 14)):
        ok = valid[:, l] & valid[:, r]
        if ok.sum() >= 5:
            v = np.median((X[ok, l] - X[ok, r])[:, [0, 2]], axis=0)
            if np.linalg.norm(v) > 1e-3:
                return v / np.linalg.norm(v)
    return np.array([1.0, 0.0])


def vertical_only(root):
    out = np.zeros((len(root), 3))
    out[:, 1] = root[:, 1]
    return out


def nmpjpe(P, G, valid):
    """Mean joint error (mm) after removing the root and the best single scale, over joints the target has."""
    P, G = P - P[:, :1], G - G[:, :1]
    m = valid & valid[:, :1]
    if m.sum() < 20:
        return np.nan
    s = (P[m] * G[m]).sum() / max((P[m] ** 2).sum(), 1e-9)
    return 1000 * np.linalg.norm(s * P[m] - G[m], axis=1).mean()


def prepare(task, name, root):
    df = D.rep_table(root)
    df = df[df.task_id == task]
    rows, err = [], []
    feat = {k: [] for k in ("2D", "MB", "oracle")}
    seq = {k: [] for k in ("2D", "MB", "oracle")}
    for r in df.itertuples():
        path = os.path.join(root, "grading", name, r.stub + ".npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        h, P, X, valid, Rcf = z["h36m_2d"], z["P"], z["X"], z["valid"], z["R_cam_to_floor"]
        n2 = [F.normalise(h[c, :, :, :2], h[c, :, :, 2], lay=L) for c in CAMS]
        if any(n is None for n in n2):
            continue
        Xb = turn(X, body_lateral(X, valid))
        no = F.normalise_seq(Xb, valid, min_scale=0.05, lay=L)
        if no is None:
            continue
        nm, e = [], []
        every = np.ones(P.shape[1:3], bool)
        for c in CAMS:
            Pf = P[c] @ Rcf[c].T                            # camera axes -> (lateral, up, depth)
            e.append(nmpjpe(Pf, X, valid))
            lo, hi = n2[c][2]["span"]
            Pb = turn(Pf, body_lateral(Pf, every))[lo:hi + 1]
            n = F.normalise_seq(Pb, every[lo:hi + 1], min_scale=1e-4, lay=L)
            if n is None:
                break
            nm.append((n[0], np.column_stack([np.zeros(len(n[0])), n2[c][1][:, 1], np.zeros(len(n[0]))])))
        if len(nm) < 3:
            continue
        rows.append(r); err.append(e)
        o = (no[0], vertical_only(no[1]))
        feat["2D"].append([list(F.rep_features(*n[:2], lay=L).values()) for n in n2])
        seq["2D"].append([F.resample(*n[:2]) for n in n2])
        feat["MB"].append([list(F.rep_features(*n, lay=L).values()) for n in nm])
        seq["MB"].append([F.resample(*n) for n in nm])
        feat["oracle"].append(list(F.rep_features(*o, lay=L).values()))
        seq["oracle"].append(F.resample(*o))
    m = pd.DataFrame(rows).reset_index(drop=True)
    X = {"RF": {k: np.array(v, float) for k, v in feat.items()}, "CNN": {k: np.array(v) for k, v in seq.items()}}
    return m, X, np.array(err)


def run_task(task, name, repeats, root):
    m, X, err = prepare(task, name, root)
    cv = (m.split != "test").values
    m = m[cv].reset_index(drop=True)
    X = {mod: {k: v[cv] for k, v in d.items()} for mod, d in X.items()}
    y, g = m.y.values, m.child.values
    N = len(y)
    print(f"\n================ {task}  ({name}) ================")
    print(f"CV set: {N} reps, {m.child.nunique()} children; Bad/Good/Perfect = {np.bincount(y, minlength=K).tolist()}")
    print("MotionBERT vs triangulated joints, root-relative, scale removed (N-MPJPE, mm), median over reps: "
          + ", ".join(f"cam{c + 1} {np.nanmedian(err[cv][:, c]):.0f}" for c in CAMS))

    trains = ["cam1", "all"]
    probs = {}
    for mod in MODELS:
        for kind in ("2D", "MB"):
            for tr_name in trains:
                for c in CAMS:
                    probs[(mod, kind, tr_name, c)] = np.zeros((N, K))
        probs[(mod, "oracle", "-", 0)] = np.zeros((N, K))
    for rep in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, g):
            for mod, fit in MODELS.items():
                for kind in ("2D", "MB"):
                    A = X[mod][kind]
                    for tr_name in trains:
                        if tr_name == "all":
                            Xtr = np.concatenate([A[tr, c] for c in CAMS]); ytr = np.tile(y[tr], 3); gtr = np.tile(g[tr], 3)
                        else:
                            Xtr, ytr, gtr = A[tr, 0], y[tr], g[tr]
                        p = fit(Xtr, ytr, gtr, np.concatenate([A[te, c] for c in CAMS]), rep)
                        for c in CAMS:
                            probs[(mod, kind, tr_name, c)][te] += p[c * len(te):(c + 1) * len(te)] / repeats
                A = X[mod]["oracle"]
                probs[(mod, "oracle", "-", 0)][te] += fit(A[tr], y[tr], g[tr], A[te], rep) / repeats
        print(f"  repeat {rep + 1}/{repeats} done", flush=True)

    def qwk(p, ii=slice(None)):
        return B.metrics(y[ii], p[ii])["qwk"]

    def front(mod, kind, tr_name, ii=slice(None)):
        return qwk(probs[(mod, kind, tr_name, 0)], ii)

    def off(mod, kind, tr_name, ii=slice(None)):
        return np.mean([qwk(probs[(mod, kind, tr_name, c)], ii) for c in (1, 2)])

    def orc(mod, ii=slice(None)):
        return qwk(probs[(mod, "oracle", "-", 0)], ii)

    rows = []
    for mod in MODELS:
        for kind in ("2D", "MB"):
            for tr_name in trains:
                rows.append(dict(task=task, model=mod, input=kind, train=tr_name,
                                 front=round(front(mod, kind, tr_name), 3), off_axis=round(off(mod, kind, tr_name), 3)))
        rows.append(dict(task=task, model=mod, input="oracle", train="-", front=round(orc(mod), 3), off_axis=round(orc(mod), 3)))
    t = pd.DataFrame(rows)
    print("\nQWK scored on the front camera and off-axis (mean of cameras 2 and 3):")
    print(t.drop(columns="task").to_string(index=False))

    rng = np.random.default_rng(0)
    kids = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in kids}
    draws = [np.concatenate([idx[k] for k in rng.choice(kids, len(kids))]) for _ in range(1000)]
    contrasts = {
        "front, front-trained: MB minus 2D": lambda mod, ii: front(mod, "MB", "cam1", ii) - front(mod, "2D", "cam1", ii),
        "off-axis, front-trained: MB minus 2D": lambda mod, ii: off(mod, "MB", "cam1", ii) - off(mod, "2D", "cam1", ii),
        "off-axis, trained on all cams: MB minus 2D": lambda mod, ii: off(mod, "MB", "all", ii) - off(mod, "2D", "all", ii),
        "MB front-trained: off-axis minus front": lambda mod, ii: off(mod, "MB", "cam1", ii) - front(mod, "MB", "cam1", ii),
        "2D front-trained: off-axis minus front": lambda mod, ii: off(mod, "2D", "cam1", ii) - front(mod, "2D", "cam1", ii),
        "front: oracle minus MB (front-trained)": lambda mod, ii: orc(mod, ii) - front(mod, "MB", "cam1", ii),
        "off-axis: oracle minus MB (front-trained)": lambda mod, ii: orc(mod, ii) - off(mod, "MB", "cam1", ii),
        "off-axis: oracle minus MB (trained on all cams)": lambda mod, ii: orc(mod, ii) - off(mod, "MB", "all", ii),
    }
    print("\npaired contrasts in QWK (bootstrap over children, 95% interval):")
    crow = []
    for cname, fn in contrasts.items():
        for mod in MODELS:
            point = fn(mod, np.arange(N))
            dd = np.array([fn(mod, ii) for ii in draws])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            print(f"  {cname:<48} {mod:>3}  {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
            crow.append(dict(task=task, contrast=cname, model=mod, diff=round(point, 3), lo=round(lo, 3), hi=round(hi, 3)))
    oof = m[["stub", "child", "label", "y"]].copy()
    for (mod, kind, tr_name, c), p in probs.items():
        for k, l in enumerate(D.LABELS):
            oof[f"{mod}|{kind}|{tr_name}|cam{c + 1}|{l}"] = p[:, k].round(4)
    return t, pd.DataFrame(crow), oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--name", default="mb_base", help="mb_infer.py output folder under {root}/grading")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a = ap.parse_args()
    out = os.path.join(a.root, "grading")
    for task in a.tasks:
        t, c, oof = run_task(task, a.name, a.repeats, a.root)
        t.to_csv(os.path.join(out, f"{a.name}_{task}.csv"), index=False)
        c.to_csv(os.path.join(out, f"{a.name}_contrasts_{task}.csv"), index=False)
        oof.to_csv(os.path.join(out, f"oof_{a.name}_{task}.csv"), index=False)
        print(f"wrote {out}/{a.name}_{task}.csv, {a.name}_contrasts_{task}.csv, oof_{a.name}_{task}.csv")


if __name__ == "__main__":
    main()
