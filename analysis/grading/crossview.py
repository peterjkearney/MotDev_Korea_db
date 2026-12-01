"""Cross-view test: train the grader on one camera, score it on another.

Reps with triangulated 3D only, so every arm sees the same reps and frames and the child is the
cross-camera-validated one in all three views.  Child-grouped repeated CV, test children untouched.

Arms (random forest on summary features, and the 1D conv net on the sequence):
  2D           OpenPose keypoints of camera c
  3D cam-yaw   triangulated 3D, gravity-aligned, lateral axis = camera c's image x.  This is what a
               perfect single-camera 3D system with a floor calibration would hand over: correct pose,
               but turned about the vertical with the camera.
  3D body-yaw  the same 3D turned so the child's hip line is the lateral axis: identical whichever
               camera it came from, so it has one score.
Each is trained on camera 1 (front), camera 2, camera 3, or all three pooled, and scored on each camera.

    python analysis/grading/crossview.py --tasks B2 B4
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import baselines as B
import data as D
import features as F

K = B.K
CAMS = (0, 1, 2)
MODELS = {"RF": lambda Xtr, ytr, gtr, Xte, seed: B.fit_predict_rf(Xtr, ytr, gtr, Xte, seed=seed),
          "CNN": lambda Xtr, ytr, gtr, Xte, seed: B.fit_predict_net(Xtr, ytr, Xte)}


def turn(X, lateral):
    """Rotate (lateral, up, depth) coordinates about the vertical so `lateral` (2,) becomes the lateral axis."""
    lx, lz = lateral
    out = X.copy()
    out[..., 0] = X[..., 0] * lx + X[..., 2] * lz
    out[..., 2] = -X[..., 0] * lz + X[..., 2] * lx
    return out


def body_lateral(X, valid):
    """The child's median right-to-left hip direction on the floor plane (falls back to the shoulders)."""
    for l, r in ((12, 9), (5, 2)):
        ok = valid[:, l] & valid[:, r]
        if ok.sum() >= 5:
            v = np.median((X[ok, l] - X[ok, r])[:, [0, 2]], axis=0)
            if np.linalg.norm(v) > 1e-3:
                return v / np.linalg.norm(v)
    return np.array([1.0, 0.0])


def prepare(task, root):
    meta, seqs = D.load3d(task, root)
    rows = []
    feat = {k: [] for k in ("2D", "3Dcam", "3Dbody")}
    seq = {k: [] for k in ("2D", "3Dcam", "3Dbody")}
    yaw = []
    for r in meta.itertuples():
        d = seqs[r.stub]
        n2 = [F.normalise(d["xy_all"][c], d["conf_all"][c]) for c in CAMS]
        n3 = [F.normalise_seq(turn(d["X"], d["cam_lateral"][c]), d["valid"], min_scale=0.05) for c in CAMS]
        nb = F.normalise_seq(turn(d["X"], body_lateral(d["X"], d["valid"])), d["valid"], min_scale=0.05)
        if any(n is None for n in n2 + n3 + [nb]):
            continue
        rows.append(r)
        feat["2D"].append([F.rep_features(*n[:2]) for n in n2]); seq["2D"].append([F.resample(*n[:2]) for n in n2])
        feat["3Dcam"].append([F.rep_features(*n[:2]) for n in n3]); seq["3Dcam"].append([F.resample(*n[:2]) for n in n3])
        feat["3Dbody"].append(F.rep_features(*nb[:2])); seq["3Dbody"].append(F.resample(*nb[:2]))
        yaw.append(np.degrees(np.arctan2(d["cam_lateral"][:, 1], d["cam_lateral"][:, 0])))
    m = pd.DataFrame(rows).reset_index(drop=True)
    X = {"RF": {}, "CNN": {}}
    for k in ("2D", "3Dcam"):                               # (N, 3 cams, ...)
        X["RF"][k] = np.array([[list(f.values()) for f in rep] for rep in feat[k]], float)
        X["CNN"][k] = np.array(seq[k])
    X["RF"]["3Dbody"] = np.array([list(f.values()) for f in feat["3Dbody"]], float)
    X["CNN"]["3Dbody"] = np.array(seq["3Dbody"])
    return m, X, np.array(yaw)


def run_task(task, repeats, root):
    m, X, yaw = prepare(task, root)
    cv = (m.split != "test").values
    m = m[cv].reset_index(drop=True)
    X = {mod: {k: v[cv] for k, v in d.items()} for mod, d in X.items()}
    y, g = m.y.values, m.child.values
    N = len(y)
    a = np.abs(yaw[cv])
    print(f"\n================ {task} ================")
    print(f"CV set: {N} reps, {m.child.nunique()} children; Bad/Good/Perfect = {np.bincount(y, minlength=K).tolist()}")
    print(f"camera angle from camera 1 about the vertical, median [10th-90th pct]: "
          f"cam2 {np.median(a[:, 1]):.0f} [{np.percentile(a[:, 1], 10):.0f}-{np.percentile(a[:, 1], 90):.0f}] deg, "
          f"cam3 {np.median(a[:, 2]):.0f} [{np.percentile(a[:, 2], 10):.0f}-{np.percentile(a[:, 2], 90):.0f}] deg")

    trains = ["cam1", "cam2", "cam3", "all"]
    probs = {}                                              # (model, kind, train, test cam) -> (N, K)
    for mod in MODELS:
        for kind in ("2D", "3Dcam"):
            for tr_name in trains:
                for c in CAMS:
                    probs[(mod, kind, tr_name, c)] = np.zeros((N, K))
        probs[(mod, "3Dbody", "-", 0)] = np.zeros((N, K))
    for rep in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, g):
            for mod, fit in MODELS.items():
                for kind in ("2D", "3Dcam"):
                    A = X[mod][kind]
                    for tr_name in trains:
                        if tr_name == "all":
                            Xtr = np.concatenate([A[tr, c] for c in CAMS]); ytr = np.tile(y[tr], 3); gtr = np.tile(g[tr], 3)
                        else:
                            Xtr, ytr, gtr = A[tr, int(tr_name[-1]) - 1], y[tr], g[tr]
                        p = fit(Xtr, ytr, gtr, np.concatenate([A[te, c] for c in CAMS]), rep)
                        for c in CAMS:
                            probs[(mod, kind, tr_name, c)][te] += p[c * len(te):(c + 1) * len(te)] / repeats
                A = X[mod]["3Dbody"]
                probs[(mod, "3Dbody", "-", 0)][te] += fit(A[tr], y[tr], g[tr], A[te], rep) / repeats
        print(f"  repeat {rep + 1}/{repeats} done", flush=True)

    # headline quantities per model: probabilities pooled over the cameras named
    def qwk(p, idx=slice(None)):
        return B.metrics(y[idx], p[idx])["qwk"]

    rows = []
    for (mod, kind, tr_name, c), p in probs.items():
        rows.append(dict(task=task, model=mod, input=kind, train=tr_name, test=f"cam{c + 1}" if kind != "3Dbody" else "any",
                         **{k: round(v, 3) for k, v in B.metrics(y, p).items()}))
    t = pd.DataFrame(rows)
    for mod in MODELS:
        for kind in ("2D", "3Dcam"):
            print(f"\n{mod}, {kind}: QWK, rows = trained on, columns = scored on")
            print(t[(t.model == mod) & (t.input == kind)].pivot(index="train", columns="test", values="qwk")
                  .reindex(trains).to_string())
        print(f"{mod}, 3D body-yaw (same from any camera): QWK {qwk(probs[(mod, '3Dbody', '-', 0)]):.3f}")

    # paired contrasts, bootstrap over children; off-axis = mean QWK over cameras 2 and 3
    rng = np.random.default_rng(0)
    kids = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in kids}
    draws = [np.concatenate([idx[k] for k in rng.choice(kids, len(kids))]) for _ in range(1000)]

    def off(mod, kind, tr_name, ii):
        return np.mean([qwk(probs[(mod, kind, tr_name, c)], ii) for c in (1, 2)])

    contrasts = {
        "2D: front-trained, off-axis minus front": lambda mod, ii: off(mod, "2D", "cam1", ii) - qwk(probs[(mod, "2D", "cam1", 0)], ii),
        "3D cam-yaw: front-trained, off-axis minus front": lambda mod, ii: off(mod, "3Dcam", "cam1", ii) - qwk(probs[(mod, "3Dcam", "cam1", 0)], ii),
        "off-axis, front-trained: 3D cam-yaw minus 2D": lambda mod, ii: off(mod, "3Dcam", "cam1", ii) - off(mod, "2D", "cam1", ii),
        "off-axis: 3D body-yaw minus front-trained 2D": lambda mod, ii: qwk(probs[(mod, "3Dbody", "-", 0)], ii) - off(mod, "2D", "cam1", ii),
        "off-axis: 3D body-yaw minus 2D trained on all cams": lambda mod, ii: qwk(probs[(mod, "3Dbody", "-", 0)], ii) - off(mod, "2D", "all", ii),
        "off-axis, 2D: trained on all cams minus front only": lambda mod, ii: off(mod, "2D", "all", ii) - off(mod, "2D", "cam1", ii),
    }
    print("\npaired contrasts in QWK (bootstrap over children, 95% interval):")
    crow = []
    for name, fn in contrasts.items():
        for mod in MODELS:
            point = fn(mod, np.arange(N))
            dd = np.array([fn(mod, ii) for ii in draws])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            print(f"  {name:<52} {mod:>3}  {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
            crow.append(dict(task=task, contrast=name, model=mod, diff=round(point, 3), lo=round(lo, 3), hi=round(hi, 3)))
    return t, pd.DataFrame(crow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a = ap.parse_args()
    out = os.path.join(a.root, "grading")
    for task in a.tasks:
        t, c = run_task(task, a.repeats, a.root)
        t.to_csv(os.path.join(out, f"crossview_{task}.csv"), index=False)
        c.to_csv(os.path.join(out, f"crossview_contrasts_{task}.csv"), index=False)
        print(f"wrote {out}/crossview_{task}.csv and crossview_contrasts_{task}.csv")


if __name__ == "__main__":
    main()
