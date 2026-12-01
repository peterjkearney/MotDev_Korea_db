#!/usr/bin/env python3
"""check_rescued_fits.py -- are the pseudo-GT fits of reps rescued in the viewer as trustworthy as those of reps
that passed every gate?

Reps rejected by GT3D_v5's bone gate alone (review group '04 rep: bone lengths off only') can be kept in the viewer
with the tag 'looks fine (gate too strict)'.  The worry is that the pseudo-GT fit of such a rep follows the prior
and the smoothing rather than the child.  Three groups of reps are fitted the same way (pseudo_gt.py, the child's
fit_v3 body, --lam-smooth 0.1 as the full run) and scored on the same numbers:

    reference   reps that passed every gate (group 18), from the same children as the kept reps
    kept        group 04 reps tagged 'looks fine' in the viewer
    control     group 04 reps tagged with a problem (poor detection, left-right swap, ...): the metrics should
                flag these -- if they do not, they would not catch a bad kept rep either

Per rep (H36M eval joints unless noted):

    residual_limbs_mm   median distance, fitted body keypoint -> triangulated keypoint, limbs: the fit's body has
                        the child's fixed limb lengths, so triangulated lengths that are off show up here
    frame_ok            share of frames training would score (>= 12 keypoints, residual <= 30 mm, pelvis seen;
                        build_dataset.py's rule)
    observed_limbs      share of hip / knee / shoulder / elbow orientations the keypoints determine (obs_swing);
                        the rest is the fit's guess
    coverage            share of eval joint-frames the per-joint bone gate kept (the data the fit had)
    loo_fit_mm          median distance, fit -> held-out-camera target (triangulated WITHOUT camera c), per camera
    loo_excess_mm       loo_fit_mm minus the all-camera triangulation's own distance to that target: how much worse
                        the fit agrees with the held-out cameras than the data it was fitted to
    proj_worst_px       the fit projected into each camera vs that camera's OpenPose 2D, median per camera, worst
                        camera (a camera the fit disagrees with)
    accel_fit           median joint acceleration of the fit (mm/frame^2): flicker

A kept rep is FLAGGED where any metric is worse than the reference's 90th percentile (10th for the shares).
Flagged reps are worth rendering (--render) and watching; the training-side test is still to train with and
without the kept reps and compare dev-kid error.

Rejected reps are not saved by a normal build, so stage 'prepare' rebuilds the sessions involved with --save-all
into a separate folder ({set}/GT3D_v5_all; GT3D_v5 is not touched) and checks the usable reps came out the same.

    python3 training/check_rescued_fits.py --stage prepare        # rebuild the sessions (minutes per session)
    python3 training/check_rescued_fits.py --stage fit --workers 4 # fit every rep (re-runs skip done fits)
    python3 training/check_rescued_fits.py --stage report [--render]
    python3 training/check_rescued_fits.py                         # all three

Re-run after reviewing more reps: new sessions are rebuilt, done fits are kept.
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, 'training'))
KOREA = '/Volumes/Sandisk_SSD/MotorDevelopment/Korea'
PY = sys.executable
KEEP_TAG = 'looks fine'
GROUP_04 = '04 rep: bone lengths off only'
GROUP_OK = '18 usable'
LAM = '0.1'
# metric -> True when higher is worse
METRICS = {'residual_limbs_mm': True, 'frame_ok': False, 'observed_limbs': False, 'coverage': False,
           'loo_fit_mm': True, 'loo_excess_mm': True, 'proj_worst_px': True, 'accel_fit': True}


def pick_reps(args):
    """(kind, set, child, stub) for kept / control / reference reps of children with a fit_v3 body."""
    d = pd.read_csv(args.csv, dtype=str).fillna('')
    bodies = {f[:4] for f in os.listdir(args.fits) if f.endswith('.npz')}
    g4 = d[d.group == GROUP_04]
    kept = g4[g4.verdict.str.contains(KEEP_TAG)]
    control = g4[(g4.verdict != '') & ~g4.verdict.str.contains(KEEP_TAG)]
    no_body = sorted(set(kept.child) - bodies)
    kept, control = kept[kept.child.isin(bodies)], control[control.child.isin(bodies)]
    children = sorted(set(kept.child) | set(control.child))
    ok = d[(d.group == GROUP_OK) & d.child.isin(children)].sort_values('stub')
    # reference: spread evenly over the children, up to --n-ref reps
    per = max(1, int(np.ceil(args.n_ref / max(len(children), 1))))
    ref = pd.concat([x.iloc[np.unique(np.linspace(0, len(x) - 1, min(per, len(x))).round().astype(int))]
                     for _, x in ok.groupby('child')]) if len(ok) else ok
    out = [(k, r['set'], r['child'], r['stub']) for k, df in (('kept', kept), ('control', control),
                                                                ('reference', ref)) for _, r in df.iterrows()]
    n_kept_all = int((d[d.group == GROUP_04].verdict.str.contains(KEEP_TAG)).sum())
    return out, no_body, n_kept_all


def prepare(args, reps):
    """Rebuild the sessions of the picked reps with --save-all into {set}/{gt3d_all}; skip ones already there."""
    for st in sorted({r[1] for r in reps}):
        subs = sorted({r[2] for r in reps if r[1] == st})
        todo = [u for u in subs if not os.path.exists(f'{args.root}/{st}/{args.gt3d_all}/{u}/session_summary.json')]
        print(f'set {st}: {len(subs)} sessions, {len(todo)} to rebuild with --save-all', flush=True)
        if not todo:
            continue
        cmd = [PY, os.path.join(_ROOT, 'korea_gt', 'build_child_gt.py'), '--set', st, '--root', args.root,
               '--data', f'{args.root}/{st}/{args.aligned}', '--out', f'{args.root}/{st}/{args.gt3d_all}',
               '--setup-search', 'cluster', '--save-all', '--workers', str(args.workers), '--subjects', ','.join(todo)]
        subprocess.run(cmd, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1'})
    # the usable reps must come out as GT3D_v5 has them (same build, same data)
    diff = []
    for st, u in sorted({(r[1], r[2]) for r in reps}):
        a = json.load(open(f'{args.root}/{st}/{args.gt3d}/{u}/session_summary.json'))
        b = json.load(open(f'{args.root}/{st}/{args.gt3d_all}/{u}/session_summary.json'))
        ua = {r['stub'] for r in a.get('reps', []) if r.get('usable')}
        ub = {r['stub'] for r in b.get('reps', []) if r.get('usable')}
        if ua != ub:
            diff.append(f'{u}: only in {args.gt3d} {sorted(ua - ub)}, only in {args.gt3d_all} {sorted(ub - ua)}')
    print('usable reps identical to ' + args.gt3d if not diff else
          f'WARNING usable reps differ in {len(diff)} sessions:\n  ' + '\n  '.join(diff), flush=True)


def fit_one(job):
    """Fit one rep (as pseudo_gt.py's full run does) and save it; returns (stub, seconds or error)."""
    import torch
    torch.set_num_threads(1)
    import pseudo_gt as PG
    root, gt3d_all, fits, path, st, u, rep = job
    try:
        X, z = PG.load_rep(os.path.join(root, st, gt3d_all), rep)
        fit = np.load(os.path.join(fits, f'{u}.npz'), allow_pickle=True)
        base_args = dict(robust_mm=30.0, lam_torso=100.0, lam_pose=1.0, iters=300, gap_frames=1)
        a0 = types.SimpleNamespace(**base_args, lam_smooth=0.0, lam_smooth_rot=0.0)
        a = types.SimpleNamespace(**base_args, lam_smooth=float(LAM), lam_smooth_rot=0.0)
        base, _, secs = PG.fit_rep(X, fit, a0, lambda m: None)
        init = {k: getattr(base, k).detach().numpy() for k in ('root', 'trans', 'pose')}
        model, names, s2 = PG.fit_rep(X, fit, a, lambda m: None, init=init)
        s = PG.score(model, names, X, z, 1)
        PG.save_fit(path, model, fit, s, a, a, secs + s2,
                    dict(subject=u, rep=rep, fit_file=f'{u}.npz', loo_fit_med=s['loo_fit_med'],
                         loo_tri_med=s['loo_tri_med'], acc_fit=s['acc_fit']))
        return rep, secs + s2
    except Exception as e:
        return rep, f'{type(e).__name__}: {e}'


def fit_path(args, rep):
    return os.path.join(args.out_dir, 'fits', f'{rep}_lam{LAM}.npz')


def fit_all(args, reps):
    jobs = [(args.root, args.gt3d_all, args.fits, fit_path(args, r), st, u, r) for _, st, u, r in reps
            if not os.path.exists(fit_path(args, r))
            and os.path.exists(f'{args.root}/{st}/{args.gt3d_all}/{u}/{r}.npz')]
    missing = [r for _, st, u, r in reps if not os.path.exists(f'{args.root}/{st}/{args.gt3d_all}/{u}/{r}.npz')]
    print(f'{len(reps)} reps, {len(jobs)} to fit, {len(reps) - len(jobs) - len(missing)} done'
          + (f', {len(missing)} have no 3D (run --stage prepare): {", ".join(missing[:10])}' if missing else ''),
          flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for i, (rep, res) in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            msg = f'{res:.0f}s' if isinstance(res, float) else f'FAILED {res}'
            el = time.time() - t0
            print(f'[{i}/{len(jobs)}] {rep}: {msg} | {el / 60:.0f} min, ~{el / i * (len(jobs) - i) / 60:.0f} min left',
                  flush=True)


def metrics(args, st, u, rep):
    """The per-rep numbers above, from the saved fit and its GT3D file."""
    import pseudo_gt as PG
    f = np.load(fit_path(args, rep), allow_pickle=True)
    z = np.load(f'{args.root}/{st}/{args.gt3d_all}/{u}/{rep}.npz')
    ev = z['eval_joint_mask_h36m']
    obs = f['obs_swing']
    ok = (f['n_keypoints'] >= 12) & (f['frame_residual_mm'] <= 30.0) & obs[:, PG.F.S24['Pelvis']]
    limbs = [i for g in ('hips', 'knees', 'shoulders', 'elbows') for i in PG.OBS_REPORT[g]]
    res = f['residual_mm']
    limb_idx = [PG.B[n] for n in PG.GROUPS['limbs']]
    H = f['H36M_model'].astype(float)                                       # camera 1, m
    R, t, K = z['R_world_to_cam'], z['t_world_to_cam'], z['K_1080']
    proj = []
    for c in range(3):
        Hc = ((H - t[0]) @ R[0]) @ R[c].T + t[c]
        uv = Hc @ K[c].T
        uv = uv[..., :2] / uv[..., 2:]
        x2d = z['h36m_2d'][c]
        m = (x2d[..., 2] > 0) & np.isfinite(uv).all(-1) & ok[:, None] & ev[None]
        proj.append(float(np.median(np.linalg.norm(uv - x2d[..., :2], axis=-1)[m])) if m.any() else np.nan)
    return dict(residual_limbs_mm=float(np.nanmedian(res[:, limb_idx])), frame_ok=float(ok.mean()),
                observed_limbs=float(obs[:, limbs].mean()), coverage=float(z['valid_h36m_gated'][:, ev].mean()),
                loo_fit_mm=float(f['loo_fit_med']), loo_excess_mm=float(f['loo_fit_med'] - f['loo_tri_med']),
                proj_worst_px=float(np.nanmax(proj)) if np.isfinite(proj).any() else np.nan,
                accel_fit=float(f['acc_fit']), frames=len(ok))


def report(args, reps, d):
    rows = []
    for kind, st, u, rep in reps:
        if os.path.exists(fit_path(args, rep)):
            rows.append(dict(kind=kind, set=st, child=u, stub=rep, **metrics(args, st, u, rep)))
    t = pd.DataFrame(rows)
    if t.empty or not (t.kind == 'reference').any():
        raise SystemExit('no fitted reference reps yet: run --stage fit')
    ref = t[t.kind == 'reference']
    thr = {m: ref[m].quantile(0.9 if hi else 0.1) for m, hi in METRICS.items()}
    t['flags'] = t.apply(lambda r: ', '.join(m for m, hi in METRICS.items()
                                             if (r[m] > thr[m] if hi else r[m] < thr[m])), axis=1)
    t['n_flags'] = t['flags'].map(lambda s: len(s.split(', ')) if s else 0)
    v = d.set_index('stub')
    t['verdict'] = t.stub.map(v.verdict)
    t['notes'] = t.stub.map(v.notes)
    t['bone_dev'] = t.stub.map(v.bone_dev)
    t = t.sort_values(['kind', 'n_flags'], ascending=[True, False])
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, 'fit_check.csv')
    t.to_csv(out, index=False)

    pd.set_option('display.width', 200)
    print(f'\nmedian per group (threshold = reference p90, p10 for frame_ok / observed_limbs / coverage):')
    med = t.groupby('kind')[list(METRICS)].median().T
    med['threshold'] = pd.Series(thr)
    print(med.round(3).to_string())
    print('\nshare of reps flagged on each metric:')
    print(t.groupby('kind').apply(lambda g: pd.Series({m: (g['flags'].str.contains(m)).mean() for m in METRICS}
                                                       | {'any': (g.n_flags > 0).mean(), 'n': len(g)})).round(2)
          .to_string())
    k = t[(t.kind == 'kept') & (t.n_flags > 0)]
    print(f'\nkept reps flagged: {len(k)}/{(t.kind == "kept").sum()}  (2+ metrics: {(k.n_flags >= 2).sum()})')
    for _, r in k.iterrows():
        print(f'  {r.stub}: {r["flags"]}')
    print(f'\nwrote {out}')
    if args.render:
        todo = k[k.n_flags >= args.render_min_flags].stub.tolist()
        print(f'rendering {len(todo)} flagged kept reps -> {args.out_dir}/render', flush=True)
        for rep in todo:
            subprocess.run([PY, os.path.join(_ROOT, 'training', 'render_pseudo_gt.py'), '--fit', fit_path(args, rep),
                            '--root', args.root, '--gt3d', args.gt3d_all, '--azimuth', '90',
                            '--out-dir', os.path.join(args.out_dir, 'render')], check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=['prepare', 'fit', 'report', 'all'], default='all')
    ap.add_argument('--csv', default=f'{KOREA}/rep_review_v5.csv')
    ap.add_argument('--root', default=KOREA)
    ap.add_argument('--aligned', default='Aligned_v5')
    ap.add_argument('--gt3d', default='GT3D_v5', help='the build the review sheet came from')
    ap.add_argument('--gt3d-all', default='GT3D_v5_all', help='rebuild with --save-all (rejected reps saved too)')
    ap.add_argument('--fits', default=os.path.join(_ROOT, 'analysis', 'joint_calib', 'out', 'fit_v3'))
    ap.add_argument('--out-dir', default=f'{KOREA}/fit_check_v5')
    ap.add_argument('--n-ref', type=int, default=80, help='reference reps (group 18), spread over the same children')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--render', action='store_true', help='report: render the flagged kept reps')
    ap.add_argument('--render-min-flags', type=int, default=1)
    args = ap.parse_args()

    d = pd.read_csv(args.csv, dtype=str).fillna('')
    reps, no_body, n_kept_all = pick_reps(args)
    n = {k: sum(r[0] == k for r in reps) for k in ('kept', 'control', 'reference')}
    print(f"{n_kept_all} group-04 reps kept in the viewer; {n['kept']} have a fit_v3 body (no body, cannot be "
          f"pseudo-GT fitted: {len(no_body)} children {', '.join(no_body)}); control {n['control']}, "
          f"reference {n['reference']}", flush=True)
    if args.stage in ('prepare', 'all'):
        prepare(args, reps)
    if args.stage in ('fit', 'all'):
        fit_all(args, reps)
    if args.stage in ('report', 'all'):
        report(args, reps, d)


if __name__ == '__main__':
    main()
