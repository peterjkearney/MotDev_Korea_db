"""Label audit for movement grading on the Korea set.

Reads rep_review_v5.csv (one row per rep: label, split, gate outcome) and the raw
per-camera JSONs (label only, from the file tail), and reports per task:
  - class balance (Perfect / Good / Bad), reps and children
  - whether the three cameras agree on the label
  - how much the label varies within a child (rep-level vs child-level signal)
  - label vs rep duration and rep number (what a no-pose "floor" model can use)
  - label vs 3D usability (is the triangulated subset a biased sample of grades?)

    python grading/label_audit.py [--root /Volumes/Sandisk_SSD/MotorDevelopment/Korea]

Writes {GRADING_ROOT}/label_audit.csv (one row per task; GRADING_ROOT defaults to MovementGrading/ beside --root)
and prints the tables.
"""
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

LABELS = ["Bad", "Good", "Perfect"]
LABEL_RE = re.compile(rb'"label"\s*:\s*"(\w+)"')


def tail_label(path):
    """Label of one raw camera JSON; it is stored after the frame list, so read the tail only."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 400))
            m = LABEL_RE.search(f.read())
        return m.group(1).decode() if m else None
    except OSError:
        return None


def camera_labels(df, root):
    paths = [(i, c, os.path.join(root, r.set, f"{r.stub}_{c}.json"))
             for i, r in df.iterrows() for c in (1, 2, 3)]
    with ThreadPoolExecutor(16) as ex:
        labs = list(ex.map(lambda p: tail_label(p[2]), paths))
    out = pd.DataFrame(index=df.index, columns=[1, 2, 3], dtype=object)
    for (i, c, _), lab in zip(paths, labs):
        out.at[i, c] = lab
    return out


def majority_baseline(y):
    return y.value_counts(normalize=True).max()


def child_level_accuracy(g):
    """Leave-one-rep-out: predict a rep's label from the child's other reps of the same task
    (mode, ties -> task majority). High = the grade is mostly a property of the child."""
    task_mode = g.label.mode().iat[0]
    hit = n = 0
    for _, c in g.groupby("child"):
        if len(c) < 2:
            continue
        for i in c.index:
            m = c.label.drop(i).mode()
            pred = m.iat[0] if len(m) == 1 else task_mode
            hit += pred == c.label[i]
            n += 1
    return hit / n if n else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Volumes/Sandisk_SSD/MotorDevelopment/Korea")
    ap.add_argument("--skip-raw", action="store_true", help="skip the per-camera raw JSON label check")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.root, "rep_review_v5.csv"))
    df["y"] = df.label.map({l: i for i, l in enumerate(LABELS)})
    df["task_id"] = df.set + df.action.astype(str)
    df["has3d"] = df.stage_failed.eq("usable")
    # the sheet's own split column can predate additions to splits.json, so take the split from the file
    sp = json.load(open(os.path.join(os.path.dirname(__file__), "..", "pipeline", "datasets", "korea", "splits.json")))
    df["split"] = df.child.map({c: k for k in ("train", "dev", "test") for c in sp[k]}).fillna("none")
    pd.set_option("display.width", 200)

    if not a.skip_raw:
        cam = camera_labels(df, a.root)
        present = cam.notna().sum(axis=1)
        agree = cam.apply(lambda r: r.dropna().nunique() <= 1, axis=1)
        match = cam.apply(lambda r: r.dropna().iloc[0] if r.notna().any() else None, axis=1).eq(df.label)
        print("== raw JSON labels ==")
        print(f"reps {len(df)}; cameras present per rep: {present.value_counts().sort_index().to_dict()}")
        print(f"cameras disagree on label: {(~agree).sum()}; csv label != raw label: {(~match & present.gt(0)).sum()}")
        if (~agree).any():
            print(pd.concat([df.stub, cam], axis=1)[~agree].head(20).to_string())

    rows = []
    for tid, g in df.groupby("task_id"):
        n = len(g)
        cnt = g.label.value_counts().reindex(LABELS, fill_value=0)
        per_child = g.groupby("child").label.nunique()
        multi = g.groupby("child").size().ge(2)
        g3 = g[g.has3d]
        cnt3 = g3.label.value_counts().reindex(LABELS, fill_value=0)
        rows.append({
            "task": tid, "name": g.task.iat[0], "reps": n, "children": g.child.nunique(),
            **{l: cnt[l] for l in LABELS},
            **{f"{l}%": round(100 * cnt[l] / n) for l in LABELS},
            "majority_acc": round(majority_baseline(g.label), 2),
            "child_mixed%": round(100 * per_child[multi].gt(1).mean()),
            "child_loo_acc": round(child_level_accuracy(g), 2),
            "rho_dur": round(g.y.corr(g.frames_raw, method="spearman"), 2),
            "rho_repno": round(g.y.corr(g.rep, method="spearman"), 2),
            "reps_3d": len(g3), "children_3d": g3.child.nunique(),
            **{f"{l}_3d": cnt3[l] for l in LABELS},
            "usable%_Bad": round(100 * g[g.label.eq("Bad")].has3d.mean()) if cnt["Bad"] else np.nan,
            "usable%_Perfect": round(100 * g[g.label.eq("Perfect")].has3d.mean()) if cnt["Perfect"] else np.nan,
        })
    t = pd.DataFrame(rows).set_index("task")
    print("\n== class balance per task (all reps) ==")
    print(t[["name", "reps", "children", *LABELS, *[f"{l}%" for l in LABELS], "majority_acc"]].to_string())
    print("\n== where the signal sits ==")
    print("child_mixed%: children (>=2 reps) whose reps got more than one label")
    print("child_loo_acc: accuracy predicting a rep from the same child's other reps (vs majority_acc)")
    print("rho_dur / rho_repno: Spearman of grade with rep length / rep number")
    print(t[["name", "majority_acc", "child_mixed%", "child_loo_acc", "rho_dur", "rho_repno"]].to_string())
    print("\n== triangulated-3D subset (stage_failed == usable) ==")
    print(t[["name", "reps_3d", "children_3d", *[f"{l}_3d" for l in LABELS], "usable%_Bad", "usable%_Perfect"]].to_string())

    print("\n== reps by split (label counts; 'none' = child not in splits.json) ==")
    print(pd.crosstab([df.task_id, df.split], df.label)[LABELS].to_string())
    print("\n== children by split ==")
    print(df.groupby(["set", "split"]).child.nunique().unstack(fill_value=0).to_string())

    groot = os.environ.get("GRADING_ROOT", os.path.join(os.path.dirname(os.path.abspath(a.root)), "MovementGrading"))
    os.makedirs(groot, exist_ok=True)
    out = os.path.join(groot, "label_audit.csv")
    t.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
