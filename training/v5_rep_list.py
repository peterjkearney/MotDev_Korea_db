#!/usr/bin/env python3
"""v5_rep_list.py -- the reps of one split that go into a GT3D_v5 training / dev dataset, each labelled by source.

    gated   usable in GT3D_v5 (passed every gate), unless the viewer tagged it with a problem (any tag but
            'looks fine'): the user's rule for usable reps
    kept    rejected by GT3D_v5's gates but tagged 'looks fine (gate too strict)' in the viewer.  Train split only
            (dev scores on gated reps alone, so it measures the same thing in every run).  Their 3D is read from
            GT3D_v5_all (a --save-all rebuild; normal builds do not save rejected reps)

Only children with a fit_v3 body (pseudo-GT needs one) and in splits.json.  Writes a JSON list of
{set, subject, rep, gt3d, source}; pseudo_gt.py --rep-list fits them, build_dataset.py --rep-list builds the
dataset with a per-sequence source, finetune.py --exclude-source kept trains without them.  Prints the sessions
whose kept reps have no 3D yet (rebuild those with build_child_gt --save-all --out {set}/GT3D_v5_all).

    python3 training/v5_rep_list.py --split train --out <K>/v5_reps_train.json
    python3 training/v5_rep_list.py --split dev   --out <K>/v5_reps_dev.json
"""
import argparse
import json
import os

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KOREA = '/Volumes/Sandisk_SSD/MotorDevelopment/Korea'
KEEP_TAG = 'looks fine'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--split', required=True, help="'train' or 'dev' (or 'test')")
    ap.add_argument('--sets', default='B,C')
    ap.add_argument('--root', default=KOREA)
    ap.add_argument('--csv', default=f'{KOREA}/rep_review_v5.csv', help='the viewer review sheet (verdicts)')
    ap.add_argument('--gt3d', default='GT3D_v5')
    ap.add_argument('--gt3d-all', default='GT3D_v5_all')
    ap.add_argument('--fits', default=os.path.join(_ROOT, 'analysis', 'joint_calib', 'out', 'fit_v3'))
    ap.add_argument('--splits-json', default=os.path.join(_ROOT, 'pipeline', 'datasets', 'korea', 'splits.json'))
    ap.add_argument('--no-kept', action='store_true', help='gated reps only')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    sp = json.load(open(a.splits_json))
    bodies = {f[:4] for f in os.listdir(a.fits) if f.endswith('.npz')}
    rev = pd.read_csv(a.csv, dtype=str).fillna('').set_index('stub')
    out, no_body, problem, missing = [], set(), [], {}
    for st in a.sets.split(','):
        subs = set(sp['sets'][st][a.split])
        if a.split == 'dev':
            subs |= {u for u in sp['criteria'].get('force_dev', []) if u[0] == st}
        for u in sorted(subs):
            summ = f'{a.root}/{st}/{a.gt3d}/{u}/session_summary.json'
            if not os.path.exists(summ):
                continue
            if u not in bodies:
                no_body.add(u)
                continue
            d = json.load(open(summ))
            for r in sorted(d.get('reps', []), key=lambda r: r['stub']):
                s = r['stub']
                v = rev.verdict.get(s, '')
                if r.get('usable') and r.get('saved', True):
                    if v and KEEP_TAG not in v:
                        problem.append(f'{s} ({v})')
                        continue
                    out.append(dict(set=st, subject=u, rep=s, gt3d=a.gt3d, source='gated'))
                elif KEEP_TAG in v and a.split == 'train' and not a.no_kept:
                    if os.path.exists(f'{a.root}/{st}/{a.gt3d_all}/{u}/{s}.npz'):
                        out.append(dict(set=st, subject=u, rep=s, gt3d=a.gt3d_all, source='kept'))
                    else:
                        missing.setdefault(st, set()).add(u)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=0)
    n = pd.Series([r['source'] for r in out]).value_counts().to_dict()
    print(f"{a.split}: {len(out)} reps {n} from {len({r['subject'] for r in out})} children -> {a.out}")
    print(f'  usable reps dropped for a problem tag: {len(problem)}' + (f": {', '.join(problem)}" if problem else ''))
    print(f'  children without a fit_v3 body (left out): {len(no_body)}')
    for st, us in sorted(missing.items()):
        print(f"  kept reps with no 3D yet, set {st} ({len(us)} sessions): {','.join(sorted(us))}")


if __name__ == '__main__':
    main()
