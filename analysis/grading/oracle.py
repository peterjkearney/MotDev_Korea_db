"""Oracle arm: does triangulated 3D grade better than 2D?

On the reps that have triangulated 3D (GT3D_v5), compares the same classifiers fed
  2D   camera 1's OpenPose keypoints, on exactly the frames the 3D covers
  3D   the triangulated BODY_25 joints in the floor frame (lateral, up, depth)
with the same joints, normalisation, summary features and folds, so the only difference is the
depth axis and the triangulation's cleaning of the keypoints.  The floors are re-scored on the
same reps.  Evaluation as in baselines.py (child-grouped repeated CV, test children untouched).

    python analysis/grading/oracle.py --tasks B2 B4
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

import baselines as B
import data as D
import features as F

K = B.K


def run_task(task, repeats, use_net, root):
    meta, seqs = D.load3d(task, root)
    z = np.load(os.path.join(root, "grading", f"seq2d_{task}.npz"), allow_pickle=True)
    nt = pd.DataFrame(json.loads(str(z["meta"]))).set_index("stub").n_tracks1
    rows, f2, f3, s2, s3, qual = [], [], [], [], [], []
    for r in meta.itertuples():
        d = seqs[r.stub]
        n2 = F.normalise(d["xy"], d["conf"])
        n3 = F.normalise_seq(d["X"], d["valid"], min_scale=0.05)
        if n2 is None or n3 is None:
            continue
        rows.append(r)
        f2.append(F.rep_features(*n2[:2])); s2.append(F.resample(*n2[:2]))
        f3.append(F.rep_features(*n3[:2])); s3.append(F.resample(*n3[:2]))
        qual.append({**n2[2], "n_tracks": nt.get(r.stub, 1), "missing_frac_3d": n3[2]["missing_frac"]})
    m = pd.DataFrame(rows).reset_index(drop=True)
    X2, X3, Q = pd.DataFrame(f2), pd.DataFrame(f3), pd.DataFrame(qual)
    floor = pd.DataFrame({"log_frames": np.log([len(seqs[s]["X"]) for s in m.stub]), "rep": m.rep})
    floor_q = pd.concat([floor, Q[["missing_frac", "mean_conf", "undetected_frac", "n_tracks"]]], axis=1)
    cv = (m.split != "test").values
    m = m[cv].reset_index(drop=True)
    y, g = m.y.values, m.child.values
    print(f"\n================ {task}: reps with triangulated 3D ================")
    print(f"CV set: {len(m)} reps, {m.child.nunique()} children (test children held out: {(~cv).sum()} reps); "
          f"Bad/Good/Perfect = {np.bincount(y, minlength=K).tolist()}")
    print(f"joints interpolated: 2D {Q.missing_frac[cv].mean():.1%}, 3D {Q.missing_frac_3d[cv].mean():.1%}; "
          f"features: 2D {X2.shape[1]}, 3D {X3.shape[1]}")

    arms = {"majority": None, "floor": floor.values[cv], "floor+quality": floor_q.values[cv],
            "2D feat LR": X2.values[cv], "3D feat LR": X3.values[cv],
            "2D feat RF": X2.values[cv], "3D feat RF": X3.values[cv]}
    if use_net:
        arms["2D seq CNN"], arms["3D seq CNN"] = np.stack(s2)[cv], np.stack(s3)[cv]
    probs = {a: np.zeros((len(y), K)) for a in arms}
    for rep in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, g):
            for a, X in arms.items():
                if a == "majority":
                    p = np.tile(np.bincount(y[tr], minlength=K) / len(tr), (len(te), 1))
                elif a.endswith("CNN"):
                    p = B.fit_predict_net(X[tr], y[tr], X[te])
                elif a.endswith("RF"):
                    p = B.fit_predict_rf(X[tr], y[tr], g[tr], X[te], seed=rep)
                else:
                    p = B.fit_predict_lr(X[tr], y[tr], g[tr], X[te])
                probs[a][te] += p / repeats
        print(f"  repeat {rep + 1}/{repeats} done", flush=True)

    models = ["feat LR", "feat RF"] + (["seq CNN"] if use_net else [])
    for d in ("2D", "3D"):                                  # average of the model families' probabilities
        probs[f"{d} ensemble"] = np.mean([probs[f"{d} {k}"] for k in models], axis=0)
    ci, qwk = B.bootstrap(y, g, probs)
    table = []
    for a in probs:
        mt = B.metrics(y, probs[a])
        table.append({"task": task, "arm": a, **{k: round(v, 3) for k, v in mt.items()},
                      "qwk_lo": round(ci[a]["qwk"][0], 3), "qwk_hi": round(ci[a]["qwk"][1], 3),
                      "f1_lo": round(ci[a]["macro_f1"][0], 3), "f1_hi": round(ci[a]["macro_f1"][1], 3)})
    t = pd.DataFrame(table)
    print(t.drop(columns="task").to_string(index=False))
    print("3D minus 2D, same model, QWK (bootstrap over children, 95% interval; P = share of draws where 3D wins):")
    for k in models + ["ensemble"]:
        dd = qwk[f"3D {k}"] - qwk[f"2D {k}"]
        print(f"  {k:>9}  {np.mean(dd):+.3f}  [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]  P={np.mean(dd > 0):.2f}")
    for d in ("2D", "3D"):
        print(f"confusion matrix, {d} ensemble (rows = assessor Bad/Good/Perfect, columns = predicted):")
        print(confusion_matrix(y, probs[f"{d} ensemble"].argmax(1), labels=range(K)))
    rho = pd.Series({n: pd.Series(X3.values[cv][:, i]).corr(pd.Series(y), method="spearman")
                     for i, n in enumerate(X3.columns)})
    top = rho.reindex(rho.abs().sort_values(ascending=False).index)[:10]
    print("3D features most correlated with grade (Spearman):")
    print("  " + ", ".join(f"{n} {v:+.2f}" for n, v in top.items()))
    depth = rho[[n for n in rho.index if n.endswith((".z.mean", ".z.std", ".z.min", ".z.max")) or "pitch" in n]]
    print(f"  depth-only features: max |rho| {depth.abs().max():.2f} ({depth.abs().idxmax()}), median |rho| {depth.abs().median():.2f}")

    oof = m[["stub", "child", "label", "y", "split"]].copy()
    for a in probs:
        for k, l in enumerate(D.LABELS):
            oof[f"{a}|{l}"] = probs[a][:, k].round(4)
    return t, oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a = ap.parse_args()
    out = os.path.join(a.root, "grading")
    tables = []
    for task in a.tasks:
        t, oof = run_task(task, a.repeats, not a.no_net, a.root)
        tables.append(t)
        oof.to_csv(os.path.join(out, f"oof_oracle_{task}.csv"), index=False)
    path = os.path.join(out, f"oracle_{'_'.join(a.tasks)}.csv")
    pd.concat(tables).to_csv(path, index=False)
    print(f"\nwrote {path} and oof_oracle_*.csv")


if __name__ == "__main__":
    main()
