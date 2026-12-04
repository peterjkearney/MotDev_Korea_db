"""Grading from a MotionBERT 3D-pose model's output, against 2D and the triangulated oracle.

Same reps (those with triangulated 3D), same H36M joints (head-top dropped), same folds and models for every input:
  2D        the H36M-style 2D of camera c that MotionBERT is given
  MB        MotionBERT's 3D pose from camera c alone (mb_infer.py output), rotated to the floor with the
            camera's calibrated tilt, then turned about the vertical so the child's hip line is lateral
            (body-yaw, from MotionBERT's own hips).  MotionBERT gives no root path, so the root's vertical
            motion comes from the same camera's 2D.
  oracle    the triangulated H36M joints, body-yaw, with vertical root motion only (like-for-like with MB)
Trained on the front camera, or on all three pooled; scored on each camera.
Mesh skeletons from the pipeline (mesh_import.py: raw MotionBERT-Mesh, a refined formulation) go in as further
models; they are placed in space, so their own vertical root motion is used.  Several --name = one run on the reps
they all have, same folds, with paired contrasts between the models (later minus earlier).

    python grading/mb_arm.py --tasks B2 B4 [--name mb_base]
    python grading/mb_arm.py --tasks B2 B4 --name mb_base mesh_base mesh_C19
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


def prepare(task, names, root):
    """Features and network inputs of every rep that every model in `names` has, for 2D, each model and the oracle."""
    df = D.rep_table(root)
    df = df[df.task_id == task]
    rows, err = [], []
    kinds = ["2D", *names, "oracle"]
    feat, seq = {k: [] for k in kinds}, {k: [] for k in kinds}
    for r in df.itertuples():
        paths = [os.path.join(D.INFERENCE, n, r.stub + ".npz") for n in names]
        if not all(os.path.exists(q) for q in paths):
            continue
        zs = [np.load(q) for q in paths]
        z = zs[0]
        h, X, valid, Rcf = z["h36m_2d"], z["X"], z["valid"], z["R_cam_to_floor"]
        n2 = [F.normalise(h[c, :, :, :2], h[c, :, :, 2], lay=L) for c in CAMS]
        if any(n is None for n in n2):
            continue
        Xb = turn(X, body_lateral(X, valid))
        no = F.normalise_seq(Xb, valid, min_scale=0.05, lay=L)
        if no is None:
            continue
        per_model, e = [], []
        for zm in zs:
            P = zm["P"]
            own_root = "own_root" in zm.files and bool(zm["own_root"])
            nm = []
            for c in CAMS:
                ok = (zm["Pvalid"][c] if "Pvalid" in zm.files else np.ones(P.shape[1], bool))[:, None] & np.ones(17, bool)
                Pf = P[c] @ Rcf[c].T                        # camera axes -> (lateral, up, depth)
                e.append(nmpjpe(Pf, X, valid & ok))
                lo, hi = n2[c][2]["span"]
                Pb = turn(Pf, body_lateral(Pf, ok))[lo:hi + 1]
                n = F.normalise_seq(Pb, ok[lo:hi + 1], min_scale=1e-4, lay=L)
                if n is None or len(n[0]) != hi - lo + 1:   # the model's frames must be the 2D's frames
                    break
                # root path: the model's own vertical motion if it is placed in space, else the same camera's 2D
                up = n[1][:, 1] if own_root else n2[c][1][:, 1]
                nm.append((n[0], np.column_stack([np.zeros(len(up)), up, np.zeros(len(up))])))
            if len(nm) < 3:
                break
            per_model.append(nm)
        if len(per_model) < len(names):
            continue
        rows.append(r); err.append(e)
        o = (no[0], vertical_only(no[1]))
        feat["2D"].append([list(F.rep_features(*n[:2], lay=L).values()) for n in n2])
        seq["2D"].append([F.resample(*n[:2]) for n in n2])
        for name, nm in zip(names, per_model):
            feat[name].append([list(F.rep_features(*n, lay=L).values()) for n in nm])
            seq[name].append([F.resample(*n) for n in nm])
        feat["oracle"].append(list(F.rep_features(*o, lay=L).values()))
        seq["oracle"].append(F.resample(*o))
    m = pd.DataFrame(rows).reset_index(drop=True)
    X = {"RF": {k: np.array(v, float) for k, v in feat.items()}, "CNN": {k: np.array(v) for k, v in seq.items()}}
    return m, X, np.array(err).reshape(len(rows), len(names), 3)


def run_task(task, names, repeats, root, models=MODELS):
    m, X, err = prepare(task, names, root)
    cv = (m.split != "test").values
    m = m[cv].reset_index(drop=True)
    X = {mod: {k: v[cv] for k, v in d.items()} for mod, d in X.items()}
    y, g = m.y.values, m.child.values
    N = len(y)
    views = ["2D", *names]
    print(f"\n================ {task}  ({', '.join(names)}) ================")
    print(f"CV set: {N} reps, {m.child.nunique()} children; Bad/Good/Perfect = {np.bincount(y, minlength=K).tolist()}")
    print("model vs triangulated joints, root-relative, scale removed (N-MPJPE, mm), median over reps:")
    for i, name in enumerate(names):
        print(f"  {name:<12}" + ", ".join(f"cam{c + 1} {np.nanmedian(err[cv][:, i, c]):.0f}" for c in CAMS))

    trains = ["cam1", "all"]
    probs = {}
    for mod in models:
        for kind in views:
            for tr_name in trains:
                for c in CAMS:
                    probs[(mod, kind, tr_name, c)] = np.zeros((N, K))
        probs[(mod, "oracle", "-", 0)] = np.zeros((N, K))
    for rep in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, g):
            for mod, fit in models.items():
                for kind in views:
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
    for mod in models:
        for kind in views:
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
    contrasts = {"2D front-trained: off-axis minus front": lambda mod, ii: off(mod, "2D", "cam1", ii) - front(mod, "2D", "cam1", ii)}
    for a in names:
        contrasts.update({
            f"front, front-trained: {a} minus 2D": lambda mod, ii, a=a: front(mod, a, "cam1", ii) - front(mod, "2D", "cam1", ii),
            f"off-axis, front-trained: {a} minus 2D": lambda mod, ii, a=a: off(mod, a, "cam1", ii) - off(mod, "2D", "cam1", ii),
            f"off-axis, trained on all cams: {a} minus 2D": lambda mod, ii, a=a: off(mod, a, "all", ii) - off(mod, "2D", "all", ii),
            f"{a} front-trained: off-axis minus front": lambda mod, ii, a=a: off(mod, a, "cam1", ii) - front(mod, a, "cam1", ii),
            f"front: oracle minus {a} (front-trained)": lambda mod, ii, a=a: orc(mod, ii) - front(mod, a, "cam1", ii),
            f"off-axis: oracle minus {a} (front-trained)": lambda mod, ii, a=a: orc(mod, ii) - off(mod, a, "cam1", ii),
            f"off-axis: oracle minus {a} (trained on all cams)": lambda mod, ii, a=a: orc(mod, ii) - off(mod, a, "all", ii),
        })
    for i, a in enumerate(names):                                # later model minus earlier model
        for b in names[i + 1:]:
            contrasts.update({
                f"front, front-trained: {b} minus {a}": lambda mod, ii, a=a, b=b: front(mod, b, "cam1", ii) - front(mod, a, "cam1", ii),
                f"off-axis, front-trained: {b} minus {a}": lambda mod, ii, a=a, b=b: off(mod, b, "cam1", ii) - off(mod, a, "cam1", ii),
                f"off-axis, trained on all cams: {b} minus {a}": lambda mod, ii, a=a, b=b: off(mod, b, "all", ii) - off(mod, a, "all", ii),
            })
    print("\npaired contrasts in QWK (bootstrap over children, 95% interval):")
    crow = []
    for cname, fn in contrasts.items():
        for mod in models:
            point = fn(mod, np.arange(N))
            dd = np.array([fn(mod, ii) for ii in draws])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            print(f"  {cname:<58} {mod:>3}  {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
            crow.append(dict(task=task, contrast=cname, model=mod, diff=round(point, 3), lo=round(lo, 3), hi=round(hi, 3)))
    oof = m[["stub", "child", "label", "y"]].copy()
    for (mod, kind, tr_name, c), p in probs.items():
        for k, l in enumerate(D.LABELS):
            oof[f"{mod}|{kind}|{tr_name}|cam{c + 1}|{l}"] = p[:, k].round(4)
    return t, pd.DataFrame(crow), oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--name", nargs="+", default=["mb_base"],
                    help="inference folders under {GRADING_ROOT}/inference (mb_infer.py, mesh_import.py); several = "
                         "scored together on the reps they all have, with paired contrasts between them")
    ap.add_argument("--tag", default=None, help="output file prefix (default: the name, or 'arms' for several)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N children")
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a = ap.parse_args()
    out = D.RESULTS
    tag = a.tag or (a.name[0] if len(a.name) == 1 else "arms")
    if a.limit:
        have = {f[:-4] for f in os.listdir(os.path.join(D.INFERENCE, a.name[0]))}
        d0 = D.rep_table(a.root)
        keep = set(sorted(d0[d0.stub.isin(have) & d0.task_id.isin(a.tasks)].child.unique())[:a.limit])
        rt = D.rep_table
        D.rep_table = lambda root=D.KOREA_ROOT: (lambda d: d[d.child.isin(keep)])(rt(root))
        tag += "_smoke"
    for task in a.tasks:
        t, c, oof = run_task(task, a.name, a.repeats, a.root, {k: MODELS[k] for k in a.models})
        t.to_csv(os.path.join(out, f"{tag}_{task}.csv"), index=False)
        c.to_csv(os.path.join(out, f"{tag}_contrasts_{task}.csv"), index=False)
        oof.to_csv(os.path.join(out, f"oof_{tag}_{task}.csv"), index=False)
        print(f"wrote {out}/{tag}_{task}.csv, {tag}_contrasts_{task}.csv, oof_{tag}_{task}.csv", flush=True)


if __name__ == "__main__":
    main()
