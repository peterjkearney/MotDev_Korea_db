#!/usr/bin/env python3
"""run_korea.py -- the Korea children end to end: layout, MotionBERT, shapes, every configuration, tables.

Every step batches all trials itself and skips what is done, so this is only the ORDER and the
flags, in one place, resumable after a Colab disconnect by running it again:

    1. step_1_korea_2d      lay out the usable reps of the usable subjects (per-joint gated target)
    2. step_2a, 2b, 3, 4    MotionBERT (GPU), per-camera betas, skeleton, PnP
    3. step_2c              adult and kid shapes per subject, then the cohort-median kid shape
    4. step_4b              every configuration (formulations.py), GPU when there is one -- subject by subject,
                            each subject scored (step_8) and the tables refreshed as soon as it is done, so
                            {OUT_DIR}/results_table_tri.csv and configs_summary.txt grow while the run goes
    5. step_8               a final scoring pass (anything the per-subject loop missed)
    6. tools/results_table  the long table;  tools/compare_configs  the wide views and paired differences

    %env BIOCV_OUT=/content/drive/MyDrive/MotorDevelopment/Data/Korea
    %env MB_DIR=/content/drive/MyDrive/.../MotionBERT
    python3 datasets/korea/run_korea.py --gt3d /content/drive/MyDrive/.../Korea/B/GT3D
    python3 datasets/korea/run_korea.py --gt3d ... --configs chain --users B010,B011     # a subset
    python3 datasets/korea/run_korea.py --gt3d ... --from step_4b                        # resume from a stage
    python3 datasets/korea/run_korea.py --gt3d ... --until step_4                        # MotionBERT side only

Development subset (datasets/korea/pick_dev_subset.py writes {OUT_DIR}/dev_subset.json after step_1):
--subset runs step_2a-4, step_4b and step_8 on the subset's trials only (step_2c still fits each
subset subject's shape from all of that subject's reps) and writes its tables to {OUT_DIR}/{name}/,
apart from the full set's.  The subjects left out are the held-out set: run them once, at the end.
Each of those steps is handed the subset file and does all of its trials in ONE process (one model load),
not one process per trial.

Colab (keep the GPU busy): --batch sets step_2a's windows per forward pass (go as high as memory allows);
--shards N runs step_4b as N processes side by side over the cameras, then scores everything once --
without it step_4b goes subject by subject as described above.

    python3 datasets/korea/run_korea.py --gt3d ... --from step_2c --subset dev_subset --configs C8,C13

MotionBERT window (--clip-len, default 16; --stride, default 1; step_2a): clone the subset into a fresh OUT_DIR
(datasets/korea/clone_out_dir.py copies step_1's layout and step_2c's shapes, nothing MotionBERT made),
point BIOCV_OUT at it and run from step_2a, skipping step_2c so the shapes stay the copied ones:

    python3 datasets/korea/run_korea.py --gt3d ... --subset dev_subset --from step_2a --until step_4 --clip-len 16
    python3 datasets/korea/run_korea.py --gt3d ... --subset dev_subset --from step_4b --configs C8,C25
    python3 tools/compare_runs.py --a {old}/dev_subset/results_table_tri.csv --b {new}/dev_subset/results_table_tri.csv
"""
import argparse
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_PIPE = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _PIPE)
from config import OUT_DIR, require_out_dir, read_subset, subset_dir  # noqa: E402

STAGES = ['step_1', 'step_2a', 'step_2b', 'step_3', 'step_4', 'step_2c', 'step_4b', 'step_8', 'tables']


def run(script, *cli, cwd=_PIPE):
    cmd = [sys.executable, os.path.join(_PIPE, script), *cli]
    print(f'\n$ {os.path.relpath(cmd[1], _PIPE)} ' + ' '.join(cli), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd)
    print(f'  [{"ok" if r.returncode == 0 else "FAILED rc=" + str(r.returncode)}, {(time.time() - t0) / 60:.1f} min]', flush=True)
    return r.returncode == 0


def run_shards(script, n, *cli):
    """`script` as n processes side by side, each given --shard i/n; their lines share this output.
    CPU threads are split between them so they do not fight over the cores."""
    print(f'\n$ {script} ' + ' '.join(cli) + f'   x {n} shards', flush=True)
    env = dict(os.environ)
    threads = str(max(1, (os.cpu_count() or 1) // n))
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(k, threads)
    t0 = time.time()
    procs = [subprocess.Popen([sys.executable, os.path.join(_PIPE, script), *cli, '--shard', f'{i}/{n}'], cwd=_PIPE, env=env)
             for i in range(1, n + 1)]
    rcs = [p.wait() for p in procs]
    ok = not any(rcs)
    print(f'  [{"ok" if ok else "FAILED rc=" + str(rcs)}, {(time.time() - t0) / 60:.1f} min]', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt3d', required=True, help="build_child_gt.py's output root (rep files + session summaries)")
    ap.add_argument('--users', default=None, help='comma-separated subjects; default every usable one')
    ap.add_argument('--subset', default=None,
                    help='pick_dev_subset.py JSON (or its name under OUT_DIR): only those trials; tables to {OUT_DIR}/{name}/')
    ap.add_argument('--configs', default='all', help="formulations.py selection for step_4b and step_8 ('all', 'chain', 'loo', ids)")
    ap.add_argument('--from', dest='start', default='step_1', choices=STAGES, help='resume from this stage')
    ap.add_argument('--until', default='tables', choices=STAGES, help='stop after this stage')
    ap.add_argument('--device', default='auto', help='step_4b: cpu | cuda | auto')
    ap.add_argument('--batch', type=int, default=None,
                    help="step_2a's windows per forward pass (default: step_2a's, 64, sized for a CPU; on a GPU e.g. 1024)")
    ap.add_argument('--shards', type=int, default=1,
                    help='step_4b as this many processes side by side, each taking its share of the cameras '
                         '(scoring and tables once at the end instead of after each subject)')
    ap.add_argument('--tri', choices=['all', 'loo'], default='all',
                    help="step_8 and the tables: score against the all-camera target (default) or each camera's "
                         'leave-one-out one (separate files: error_metrics_tri_loo.npz, results_table_tri_loo.csv)')
    ap.add_argument('--clip-len', type=int, default=None,
                    help="step_2a's MotionBERT window (default: step_2a's, 16; trees made before 2026-11-13 are 81); use a fresh OUT_DIR per length "
                         '(datasets/korea/clone_out_dir.py)')
    ap.add_argument('--stride', type=int, default=None,
                    help="step_2a's frames between window samples (default 1; 3 = 10 fps on 30 fps video)")
    ap.add_argument('--flip', action='store_true', help="step_2a: average each window with its mirror image")
    ap.add_argument('--stop-on-fail', action='store_true')
    args = ap.parse_args()
    require_out_dir()
    if args.subset and args.users:
        raise SystemExit('--subset and --users: give one or the other')
    name, subset = read_subset(args.subset) if args.subset else (None, None)
    if args.subset and os.path.exists(args.subset):
        args.subset = os.path.abspath(args.subset)          # the steps run from the pipeline folder
    users = sorted(subset) if subset else (args.users.split(',') if args.users else None)

    n_trials = sum(len(a) for a in subset.values()) if subset else 0

    def units():
        """One call per unit: the whole subset (the step picks its trials from the file), each user, or everything."""
        if subset:
            return [None]
        return users if users else [None]

    def sel(u=None):
        """A step's selection: the subset file, narrowed to one user when given."""
        return [*(['--subset', args.subset] if subset else []), *(['--user', u] if u else [])]

    table_args = ['--subset', args.subset] if subset else []
    tname = 'results_table_tri.csv' if args.tri == 'all' else 'results_table_tri_loo.csv'
    compare_args = ['--table', os.path.join(subset_dir(name) if subset else OUT_DIR, tname)]
    i0, i1 = STAGES.index(args.start), STAGES.index(args.until)
    if i1 < i0:
        raise SystemExit(f'--until {args.until} comes before --from {args.start}')
    stages = STAGES[i0:i1 + 1]
    print(f'OUT_DIR {OUT_DIR}\nstages  {", ".join(stages)}' +
          (f'\nclip_len {args.clip_len} (step_2a)' if args.clip_len else '') +
          (f'\nstride  {args.stride} (step_2a)' if args.stride else '') + f'\ntarget  {args.tri}' +
          (f'\nsubset  {name}: {n_trials} trials of {len(users)} subjects' if subset else
           f'\nusers   {", ".join(users)}' if users else ''))
    ok = True
    for st in stages:
        if st == 'step_1':
            ok = run('datasets/korea/step_1_korea_2d.py', '--gt3d', args.gt3d, *(['--subjects', ','.join(users)] if users else []))
        elif st in ('step_2a', 'step_2b', 'step_3', 'step_4'):
            script = {'step_2a': 'step_2a_extract_betas.py', 'step_2b': 'step_2b_finalise_betas.py',
                      'step_3': 'step_3_extract_3d.py', 'step_4': 'step_4_PnP.py'}[st]
            extra = ['--exclude-joints', 'Hip,RHip,LHip'] if st == 'step_4' else \
                    [*(['--clip-len', str(args.clip_len)] if args.clip_len else []),
                     *(['--stride', str(args.stride)] if args.stride else []),
                     *(['--batch', str(args.batch)] if args.batch else []),
                     *(['--flip'] if args.flip else [])] if st == 'step_2a' else []
            ok = all([run(script, *sel(u), *extra) for u in units()])
        elif st == 'step_2c':
            ok = all([run('step_2c_fit_shape.py', *sel(u)) for u in units()]) \
                and run('step_2c_fit_shape.py', '--cohort')
        elif st == 'step_4b' and args.shards > 1:
            ok = run_shards('step_4b_refine.py', args.shards, *sel(), '--configs', args.configs, '--device', args.device)
            ok = run('step_8_spider_error.py', *sel(), '--gt', 'triangulated', '--tri', args.tri) and ok
            ok = run('step_8_spider_error.py', *sel(), '--gt', 'triangulated', '--tri', args.tri, '--config', 'all') and ok
            run('tools/results_table.py', '--gt', 'triangulated', '--tri', args.tri, *table_args)
            run('tools/compare_configs.py', *compare_args)
        elif st == 'step_4b':
            # subject by subject, scoring and refreshing the tables after each, so progress can be
            # read off results_table_tri.csv and configs_summary.txt while the run is going
            subjects = users or sorted(d for d in os.listdir(OUT_DIR) if os.path.isdir(os.path.join(OUT_DIR, d)) and d[:1] in 'ABC')
            for i, u in enumerate(subjects, 1):
                print(f'\n##### subject {u} ({i}/{len(subjects)})', flush=True)
                ok = run('step_4b_refine.py', *sel(u), '--configs', args.configs, '--device', args.device)
                ok = run('step_8_spider_error.py', *sel(u), '--gt', 'triangulated', '--tri', args.tri) and ok
                ok = run('step_8_spider_error.py', *sel(u), '--gt', 'triangulated', '--tri', args.tri, '--config', 'all') and ok
                run('tools/results_table.py', '--gt', 'triangulated', '--tri', args.tri, *table_args)
                run('tools/compare_configs.py', *compare_args)
                if not ok and args.stop_on_fail:
                    break
        elif st == 'step_8':
            ok = all([run('step_8_spider_error.py', *sel(u), '--gt', 'triangulated', '--tri', args.tri)
                      and run('step_8_spider_error.py', *sel(u), '--gt', 'triangulated', '--tri', args.tri, '--config', 'all')
                      for u in units()])
        elif st == 'tables':
            ok = run('tools/results_table.py', '--gt', 'triangulated', '--tri', args.tri, *table_args) and run('tools/compare_configs.py', *compare_args)
        if not ok and args.stop_on_fail:
            print(f'stopping at {st}')
            break


if __name__ == '__main__':
    main()
