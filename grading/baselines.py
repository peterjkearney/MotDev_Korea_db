"""Floor and 2D baselines for grading a rep Perfect / Good / Bad, one model per task.

Arms (all scored on the same child-grouped folds):
  majority      always the commonest class of the training folds
  floor         rep length + rep number                       (no pose at all)
  floor+quality floor + detection quality (confidence, missing joints, people in view)
  2D features   summary kinematics of the front camera's 2D pose -> logistic regression / random forest
  2D sequence   the 2D pose sequence itself -> small 1D conv net

Evaluation: repeated stratified 5-fold CV grouped by child over every child that is not in the
test split (test children are not touched here).  Each rep's out-of-fold class probabilities are
averaged over the repeats, then scored; 95% intervals and paired differences come from a
bootstrap over children.

    python analysis/grading/baselines.py --tasks B2 B4 [--cam 1] [--no-net]
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data as D
import features as F

warnings.filterwarnings("ignore")
K = 3


# ---------------------------------------------------------------- models

def fit_predict_lr(Xtr, ytr, gtr, Xte):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))
    grid = {"logisticregression__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
    gs = GridSearchCV(pipe, grid, cv=GroupKFold(4), scoring="neg_log_loss")
    gs.fit(Xtr, ytr, groups=gtr)
    return _full(gs.predict_proba(Xte), gs.classes_)


def fit_predict_rf(Xtr, ytr, gtr, Xte, seed=0):
    m = make_pipeline(SimpleImputer(strategy="median"),
                      RandomForestClassifier(500, min_samples_leaf=3, max_features="sqrt",
                                             class_weight="balanced_subsample", random_state=seed, n_jobs=-1))
    m.fit(Xtr, ytr)
    return _full(m.predict_proba(Xte), m.classes_)


def _full(p, classes):
    out = np.zeros((len(p), K))
    out[:, classes] = p
    return out


def fit_predict_net(Str, ytr, Ste, seeds=3, epochs=60, flip=None):
    """Small 1D conv net on (T, 40 or 60) sequences; mirror / scale / time-shift augmentation; seed ensemble."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(4)
    flip_idx = np.array(F.FLIP if flip is None else flip)     # the layout's left/right partners
    nj = len(flip_idx)
    nd = Str.shape[2] // (nj + 1)                           # 2 or 3 coordinates per joint, then the root path

    def augment(x):                                         # x (B, T, nj*nd + nd) numpy
        x = x.copy()
        B, T, _ = x.shape
        m = np.random.rand(B) < 0.5
        p = x[m, :, :nj * nd].reshape(-1, T, nj, nd)[:, :, flip_idx]
        p[..., 0] *= -1                                     # mirror: swap left/right joints, negate lateral axis
        x[m, :, :nj * nd] = p.reshape(-1, T, nj * nd)
        x[m, :, nj * nd] *= -1
        x *= np.random.uniform(0.9, 1.1, (B, 1, 1))
        for b in range(B):
            x[b] = np.roll(x[b], np.random.randint(-6, 7), axis=0)
        return x + np.random.normal(0, 0.02, x.shape)

    class Net(nn.Module):
        def __init__(self, cin):
            super().__init__()
            def blk(a, b):
                return nn.Sequential(nn.Conv1d(a, b, 5, padding=2), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(0.3))
            self.f = nn.Sequential(blk(cin * 2, 48), nn.MaxPool1d(2), blk(48, 64), nn.MaxPool1d(2), blk(64, 64))
            self.h = nn.Linear(128, K)

        def forward(self, x):                               # (B, T, C)
            v = torch.diff(x, dim=1, prepend=x[:, :1]) * 10
            z = self.f(torch.cat([x, v], -1).transpose(1, 2))
            return self.h(torch.cat([z.mean(-1), z.amax(-1)], 1))

    w = torch.tensor(len(ytr) / (K * np.maximum(np.bincount(ytr, minlength=K), 1)), dtype=torch.float32)
    Xte_t = torch.tensor(Ste)
    probs = np.zeros((len(Ste), K))
    for s in range(seeds):
        torch.manual_seed(s)
        np.random.seed(s)
        net = Net(Str.shape[2])
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * int(np.ceil(len(Str) / 32)))
        loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
        for _ in range(epochs):
            net.train()
            perm = np.random.permutation(len(Str))
            for i in range(0, len(perm), 32):
                b = perm[i:i + 32]
                if len(b) < 2:
                    continue
                loss = loss_fn(net(torch.tensor(augment(Str[b]), dtype=torch.float32)), torch.tensor(ytr[b]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.no_grad():
            probs += torch.softmax(net(Xte_t), 1).numpy() / seeds
    return probs


# ---------------------------------------------------------------- evaluation

def metrics(y, p):
    yhat = p.argmax(1)
    return dict(qwk=cohen_kappa_score(y, yhat, weights="quadratic", labels=range(K)),
                macro_f1=f1_score(y, yhat, average="macro", labels=range(K), zero_division=0),
                bal_acc=balanced_accuracy_score(y, yhat), acc=(y == yhat).mean())


def bootstrap(y, groups, probs, n=2000, seed=0):
    """Resample children; returns {arm: {metric: (lo, hi)}} and the per-draw qwk for paired differences."""
    rng = np.random.default_rng(seed)
    kids = np.unique(groups)
    idx = {k: np.flatnonzero(groups == k) for k in kids}
    draws = {a: [] for a in probs}
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(kids, len(kids))])
        for a, p in probs.items():
            draws[a].append(metrics(y[ii], p[ii]))
    ci = {a: {m: np.percentile([d[m] for d in v], [2.5, 97.5]) for m in v[0]} for a, v in draws.items()}
    qwk = {a: np.array([d["qwk"] for d in v]) for a, v in draws.items()}
    return ci, qwk


def run_task(task, cam, use_net, repeats, root):
    meta, seqs = D.load(task, root)
    rows, feats, S, qual = [], [], [], []
    for r in meta.itertuples():
        n = F.normalise(*seqs[r.stub][cam])
        if n is None:
            continue
        pose, root_xy, q = n
        rows.append(r)
        feats.append(F.rep_features(pose, root_xy))
        S.append(F.resample(pose, root_xy))
        qual.append(q)
    m = pd.DataFrame(rows).reset_index(drop=True)
    X2d = pd.DataFrame(feats)
    Q = pd.DataFrame(qual).drop(columns="span")
    floor = pd.DataFrame({"log_frames": X2d.log_frames, "rep": m.rep})
    floor_q = pd.concat([floor, Q, m[[f"n_tracks{cam}"]]], axis=1)
    S = np.stack(S)
    print(f"\n================ {task}  (camera {cam}) ================")
    print(f"reps with a usable 2D track: {len(m)}/{len(meta)}  (child track: {m.source.value_counts().to_dict()})")

    cv = (m.split != "test").values
    m, X2d, floor, floor_q, S = m[cv].reset_index(drop=True), X2d[cv].values, floor[cv].values, floor_q[cv].values, S[cv]
    y, g = m.y.values, m.child.values
    print(f"CV set: {len(m)} reps, {m.child.nunique()} children (test children held out: {(~cv).sum()} reps); "
          f"Bad/Good/Perfect = {np.bincount(y, minlength=K).tolist()}; {X2d.shape[1]} 2D features")

    arms = {"majority": None, "floor": floor, "floor+quality": floor_q, "2D feat LR": X2d, "2D feat RF": X2d}
    if use_net:
        arms["2D seq CNN"] = S
    probs = {a: np.zeros((len(y), K)) for a in arms}
    for rep in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X2d, y, g):
            for a, X in arms.items():
                if a == "majority":
                    p = np.tile(np.bincount(y[tr], minlength=K) / len(tr), (len(te), 1))
                elif a == "2D seq CNN":
                    p = fit_predict_net(X[tr], y[tr], X[te])
                elif a.endswith("RF"):
                    p = fit_predict_rf(X[tr], y[tr], g[tr], X[te], seed=rep)
                else:
                    p = fit_predict_lr(X[tr], y[tr], g[tr], X[te])
                probs[a][te] += p / repeats
        print(f"  repeat {rep + 1}/{repeats} done", flush=True)

    ci, qwk = bootstrap(y, g, probs)
    table = []
    for a in arms:
        mt = metrics(y, probs[a])
        table.append({"task": task, "cam": cam, "arm": a, **{k: round(v, 3) for k, v in mt.items()},
                      "qwk_lo": round(ci[a]["qwk"][0], 3), "qwk_hi": round(ci[a]["qwk"][1], 3),
                      "f1_lo": round(ci[a]["macro_f1"][0], 3), "f1_hi": round(ci[a]["macro_f1"][1], 3)})
    t = pd.DataFrame(table)
    print(t.drop(columns=["task", "cam"]).to_string(index=False))

    print("paired differences in QWK (bootstrap over children, 95% interval):")
    pairs = [("2D feat LR", "floor"), ("2D feat RF", "floor"), ("2D feat RF", "floor+quality"), ("floor+quality", "floor")]
    if use_net:
        pairs += [("2D seq CNN", "floor"), ("2D seq CNN", "2D feat RF")]
    for a, b in pairs:
        d = qwk[a] - qwk[b]
        print(f"  {a:>14} - {b:<14} {np.mean(d):+.3f}  [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")

    best = max((a for a in arms if a.startswith("2D")), key=lambda a: metrics(y, probs[a])["qwk"])
    print(f"confusion matrix, {best} (rows = assessor Bad/Good/Perfect, columns = predicted):")
    print(confusion_matrix(y, probs[best].argmax(1), labels=range(K)))

    names = list(pd.DataFrame(feats).columns)
    rho = pd.Series({n: pd.Series(X2d[:, i]).corr(pd.Series(y), method="spearman") for i, n in enumerate(names)})
    top = rho.reindex(rho.abs().sort_values(ascending=False).index)[:10]
    print("features most correlated with grade (Spearman, single feature, CV set):")
    print("  " + ", ".join(f"{n} {v:+.2f}" for n, v in top.items()))

    oof = m[["stub", "child", "label", "y", "split", "has3d", "source"]].copy()
    for a in arms:
        for k, l in enumerate(D.LABELS):
            oof[f"{a}|{l}"] = probs[a][:, k].round(4)
    return t, oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["B2", "B4"])
    ap.add_argument("--cam", type=int, default=1, help="1 front, 2 right 45 deg, 3 left 45 deg")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--root", default=D.KOREA_ROOT)
    a = ap.parse_args()
    out = os.path.join(a.root, "grading")
    tables = []
    for task in a.tasks:
        t, oof = run_task(task, a.cam, not a.no_net, a.repeats, a.root)
        tables.append(t)
        oof.to_csv(os.path.join(out, f"oof_{task}_cam{a.cam}.csv"), index=False)
    res = pd.concat(tables)
    path = os.path.join(out, f"baselines_cam{a.cam}_{'_'.join(a.tasks)}.csv")
    res.to_csv(path, index=False)
    print(f"\nwrote {path} and per-rep out-of-fold predictions (oof_*.csv)")


if __name__ == "__main__":
    main()
