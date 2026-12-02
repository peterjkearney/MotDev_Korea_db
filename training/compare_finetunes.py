#!/usr/bin/env python3
"""compare_finetunes.py -- which fine-tune is better, and is the difference real?  Plots + a report.

Two sources, both read-only:

  logs         {run}/train.log (+ history.json): the training loss as it ran (a running average, flip-augmented,
               taken mid-update) and the dev numbers printed after each epoch.  NOTE: a run's log is scored on the
               dev file it was trained with -- run1's log is on the OLD dev (FinetuneData/dev.npz), so its log curve
               is not comparable with the v5 runs'; the checkpoint scores below are.
  checkpoints  every {run}/epoch_*.bin (and the released model as epoch 0) scored here, on CPU, in eval mode:
                 dev           the v5 dev file (--dev), every sequence, as finetune.py scores it -> per sequence, so
                               per child, so a paired comparison and a bootstrap over children
                 train sample  a fixed sample of the run's own training sequences (gated and kept), scored the same
                               way -> the exact train / dev gap, and whether kept reps were learned
               Scores are cached per (run, checkpoint, data) in {out}/cache, so re-runs only score what is new.

Outputs in --out: curves_log.png, curves_ckpt.png, kept_vs_gated.png (runs with kept reps in their sample),
per_child.png (the --compare pair), report.txt.

    python3 training/compare_finetunes.py \
        --run run1=<F>/run1:train=<Korea>/FinetuneData/train.npz \
        --run v5_kept=<F>/v5_kept --run v5_nokept=<F>/v5_nokept \
        --compare v5_kept:5,v5_nokept:5 --out <F>/compare
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, 'training'))
import finetune as ft  # noqa: E402  (MotionBERT imports, CFG, CKPT, EVAL_JOINTS)
from kid_body import KidBody  # noqa: E402
from korea_data import KoreaClips  # noqa: E402
from korea_loss import korea_metrics  # noqa: E402

KOREA = '/Volumes/Sandisk_SSD/MotorDevelopment/Korea'
METRICS = ('kp', 'kp_tri', 'loo', 'loo_pa', 'rot_deg', 'dir_deg')
LABEL = dict(kp='keypoints vs pseudo-GT (mm)', kp_tri='keypoints vs triangulation (mm)', loo='vs LOO (mm)',
             loo_pa='PA vs LOO (mm)', rot_deg='orientation (deg)', dir_deg='bone direction (deg)')
# categorical slots (dataviz reference palette, light mode), assigned by run order on the command line, never cycled
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


# ------------------------------------------------------------------------------------------------- logs
def parse_log(path):
    """train: {key: [(fractional epoch, value)]}; dev: [{epoch, kp, kp_tri, loo, loo_pa, rot_deg, dir_deg, pw3d...}]"""
    train, dev, per = {}, [], None
    for line in open(path):
        m = re.search(r'(\d+) batches/epoch', line)
        if m:
            per = int(m.group(1))
        m = re.match(r'\s+epoch (\d+) \[(\d+)/(\d+)\]\s*(?:\(backbone frozen\))?\s*(.*)', line)
        if m:
            e, i, n = int(m.group(1)), int(m.group(2)), int(m.group(3))
            toks = m.group(4).split()
            for k, v in zip(toks[::2], toks[1::2]):
                train.setdefault(k, []).append((e - 1 + i / n, float(v)))
            continue
        m = re.search(r'== epoch (\d+): dev keypoints ([\d.]+) mm (?:\(vs triangulation ([\d.]+)\) )?\| vs LOO ([\d.]+) mm, '
                      r'PA ([\d.]+) \| orientation ([\d.]+) deg, bone dir ([\d.]+) deg(?: \| 3DPW MPJPE ([\d.]+) PA ([\d.]+))?',
                      line)
        if m:
            g = m.groups()
            d = dict(epoch=int(g[0]), **{k: float(v) if v else np.nan for k, v in zip(METRICS, g[1:7])})
            if g[7]:
                d['pw3d_mpjpe'], d['pw3d_pa_mpjpe'] = float(g[7]), float(g[8])
            dev.append(d)
    return train, dev, per


# ------------------------------------------------------------------------------------------------- scoring
def build_model():
    args = ft.get_config(ft.CFG)
    args.data_root = os.path.join(ft.MB_DIR, 'data', 'mesh')
    args.clip_len = 16
    model = ft.MeshRegressor(args, backbone=ft.load_backbone(args), dim_rep=args.dim_rep, hidden_dim=args.hidden_dim,
                             dropout_ratio=args.dropout)
    return model


def load_ckpt(model, path, dev='cpu'):
    ck = torch.load(path, map_location='cpu')
    model.load_state_dict({k.replace('module.', ''): v for k, v in ck['model'].items()}, strict=True)
    model.to(dev).eval()
    return ck.get('epoch')


def procrustes_batched(P, Q, w):
    """korea_loss.procrustes_err for every frame at once: per-frame mean error after the best similarity transform
    of P onto Q over the joints w (frames with < 4 joints -> NaN).  P, Q (M,J,3), w (M,J) bool."""
    wf = w.to(P.dtype)[..., None]
    n = wf.sum(1).clamp(min=1)
    p0 = (P - (P * wf).sum(1, keepdim=True) / n[:, None]) * wf
    q0 = (Q - (Q * wf).sum(1, keepdim=True) / n[:, None]) * wf
    U, S, Vt = torch.linalg.svd(p0.transpose(1, 2) @ q0)
    d = torch.sign(torch.det(U @ Vt))
    D = torch.ones_like(S)
    D[:, 2] = d
    Rm = U @ (D[..., None] * Vt)
    sc = (S * D).sum(1) / (p0 ** 2).sum((1, 2)).clamp(min=1e-12)
    e = (sc[:, None, None] * p0 @ Rm - q0).norm(dim=-1)
    err = (e * w).sum(1) / w.sum(1).clamp(min=1)
    return torch.where(w.sum(1) >= 4, err, torch.full_like(err, float('nan')))


def per_clip_metrics(theta, gt, body, eval_mask):
    """korea_loss.korea_metrics with the sums kept per clip: {metric: (sum (N,), count (N,))}.  Same masks and
    formulas, batched (no per-clip or per-frame Python loop)."""
    from korea_loss import pose_body, h36m_from_kp, MID
    N, T = theta.shape[:2]
    kp_p, G_p, ax = pose_body(body, theta[..., :72].reshape(N, T, 24, 3), gt)
    kp_t, G_t, _ = pose_body(body, gt['pose'], gt)
    ok = gt['ok'].reshape(-1).bool()
    km = gt['kp_mask'].reshape(-1, 25) & ok[:, None]
    mid_ok = km[:, MID].clone()
    km[:, MID] = False
    out = {}

    def put(k, E, M):                                 # E, M (N*T, J): per-clip masked sum and count
        M = M.reshape(N, -1)
        E = torch.where(M, E.reshape(N, -1), torch.zeros((), device=E.device, dtype=E.dtype))
        out[k] = (E.sum(1), M.sum(1))
    put('kp', (kp_p - kp_t).norm(dim=-1) * 1000.0, km)
    tri = gt['tri'].reshape(-1, 25, 3)
    put('kp_tri', (kp_p - (tri - tri[:, MID:MID + 1])).norm(dim=-1) * 1000.0, km & mid_ok[:, None])
    H = h36m_from_kp(kp_p)
    L = gt['loo3d'].reshape(-1, 17, 3)
    lm = gt['loo_ok'].reshape(-1, 17).bool() & ok[:, None] & eval_mask[None]
    lm &= gt['loo_ok'].reshape(-1, 17)[:, :1].bool()
    put('loo', ((H - H[:, :1]) - (L - L[:, :1])).norm(dim=-1) * 1000.0, lm)
    pa = procrustes_batched(H, L, lm) * 1000.0                      # per frame
    put('loo_pa', torch.nan_to_num(pa)[:, None], torch.isfinite(pa)[:, None])
    full = gt['obs_full'].reshape(-1, 24).bool() & ok[:, None]
    tr = (G_p.transpose(-1, -2) @ G_t).diagonal(dim1=-2, dim2=-1).sum(-1)
    put('rot_deg', torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))), full)
    sw = gt['obs_swing'].reshape(-1, 24).bool() & ok[:, None]
    d_p = (G_p @ ax[..., None])[..., 0]
    d_t = (G_t @ ax[..., None])[..., 0]
    put('dir_deg', torch.rad2deg(torch.arccos((d_p * d_t).sum(-1).clamp(-1, 1))), sw)
    return out


@torch.no_grad()
def score(model, body, ds, dev='cpu', batch=128, workers=0):
    """{metric: (sum per sequence, count per sequence)} over every clip of ds, indexed by the file's sequence id."""
    n = len(ds.seq_start)
    S = {k: np.zeros(n) for k in METRICS}
    N = {k: np.zeros(n) for k in METRICS}
    mask = ft.EVAL_JOINTS.to(dev)
    for x, gt in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                            pin_memory=str(dev).startswith('cuda')):
        gt = {k: v.to(dev, non_blocking=True) for k, v in gt.items()}
        theta = model(x.to(dev, non_blocking=True))[0]['theta']
        m = per_clip_metrics(theta, gt, body, mask)
        seq = gt['seq'].cpu().numpy()
        for k in METRICS:
            np.add.at(S[k], seq, m[k][0].double().cpu().numpy())
            np.add.at(N[k], seq, m[k][1].double().cpu().numpy())
    return S, N


def train_sample(path, n_gated, n_kept, seed=0, max_proj_px=15.0):
    """A fixed sample of a training file's sequences (same file + seed -> same sample): (ids, source per id)."""
    d = np.load(path, allow_pickle=True)
    ok = ~(d['seq_proj_px'] > max_proj_px)
    src = d['seq_source'] if 'seq_source' in d.files else np.full(len(ok), 'gated')
    rng = np.random.default_rng(seed)
    ids = []
    for s, k in (('gated', n_gated), ('kept', n_kept)):
        c = np.where(ok & (src == s))[0]
        ids += sorted(rng.choice(c, min(k, len(c)), replace=False).tolist())
    return np.array(sorted(ids)), src


def pooled(S, N, idx=None):
    idx = slice(None) if idx is None else idx
    return {k: S[k][idx].sum() / max(N[k][idx].sum(), 1) for k in METRICS}


def by_child(S, N, subj, k):
    out = {}
    for c in np.unique(subj):
        m = subj == c
        if N[k][m].sum():
            out[c] = (S[k][m].sum(), N[k][m].sum())
    return out


# ------------------------------------------------------------------------------------------------- plots
def style(ax, title=None, ylabel=None):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc='left')
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xlabel('epoch', color=INK2, fontsize=9)


def smooth_series(pts, per_epoch=4):
    """Training log points -> median per 1/per_epoch of an epoch (the log value is already a running average)."""
    a = np.array(pts)
    if not len(a):
        return a
    b = np.floor(a[:, 0] * per_epoch)
    return np.array([[a[b == u, 0].mean(), np.median(a[b == u, 1])] for u in np.unique(b)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True,
                    help="name=dir[:train=<npz>]  (train defaults to the v5 train file)")
    ap.add_argument('--dev', default=f'{KOREA}/datasets_v5/dataset_v5_dev.npz')
    ap.add_argument('--train', default=f'{KOREA}/datasets_v5/dataset_v5_train.npz')
    ap.add_argument('--n-gated', type=int, default=200, help='training sample: gated sequences')
    ap.add_argument('--n-kept', type=int, default=100, help='training sample: kept sequences (if the file has them)')
    ap.add_argument('--compare', default=None, help="A:ckpt,B:ckpt  (ckpt = epoch number or 'best'); "
                                                    'default: the first two runs, each at its best.bin')
    ap.add_argument('--no-score', action='store_true', help='logs only (no checkpoint scoring)')
    ap.add_argument('--epochs', default=None, help='comma list of checkpoint epochs to score (default: all found)')
    ap.add_argument('--boot', type=int, default=5000)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                    help='scoring is GPU work: ~10 s per 32 clips on a 4-core CPU, ~75 min per checkpoint')
    ap.add_argument('--limit', type=int, default=0, help='test mode: only the first N dev / sample sequences')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--batch', type=int, default=128, help='clips per forward pass (GPU memory permitting)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads or max(1, os.cpu_count() - 1))
    os.makedirs(os.path.join(a.out, 'cache'), exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    runs = []
    for spec in a.run:
        name, rest = spec.split('=', 1)
        parts = rest.split(':train=')
        runs.append(dict(name=name, dir=parts[0], train=parts[1] if len(parts) > 1 else a.train,
                         color=SERIES[len(runs)]))
    rep = [f'compare_finetunes  {time.strftime("%Y-%m-%d %H:%M")}', f'dev file: {a.dev}', '']

    # ---------------------------------------------------------------- logs
    for r in runs:
        r['log_train'], r['log_dev'], r['per'] = parse_log(os.path.join(r['dir'], 'train.log'))
        h = os.path.join(r['dir'], 'history.json')
        r['dev_file_note'] = '' if os.path.exists(h) and r['train'] == a.train else ' (its own dev file)'
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    panels = [('kp', 'Keypoints vs pseudo-GT: train (dashed, log) and dev'), ('loo', 'Dev: vs LOO'),
              ('loo_pa', 'Dev: PA vs LOO'), ('pw3d_mpjpe', '3DPW MPJPE (forgetting check)')]
    for ax, (k, title) in zip(axs.flat, panels):
        for r in runs:
            lab = r['name'] + r['dev_file_note']
            if k == 'kp' and 'pos' in r['log_train']:
                s = smooth_series(r['log_train']['pos'])
                ax.plot(s[:, 0] + 0.0, s[:, 1], color=r['color'], lw=1.5, ls=(0, (4, 2)), alpha=0.9)
            pts = [(d['epoch'], d[k]) for d in r['log_dev'] if k in d]
            if pts:
                e, v = zip(*pts)
                ax.plot(e, v, color=r['color'], lw=2, marker='o', ms=5, mec='white', mew=1.5, label=lab)
        style(ax, title, 'mm')
    axs.flat[3].set_title('3DPW MPJPE (forgetting check; 20-batch sample, noisy)', color=INK, fontsize=11, loc='left')
    from matplotlib.lines import Line2D
    h, l = axs.flat[0].get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, lw=2, marker='o', ms=5), Line2D([], [], color=INK2, lw=1.5, ls=(0, (4, 2)))]
    l += ['dev (after each epoch)', 'train (running average)']
    axs.flat[0].legend(h, l, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle('From the logs.  Train = running average during training (flip-augmented); a run marked "its own dev '
                 'file" was scored on the dev set it trained with', color=INK2, fontsize=9)
    fig.savefig(os.path.join(a.out, 'curves_log.png'), dpi=130)
    plt.close(fig)

    rep.append('LOGS (dev numbers as each run printed them; ' + 'run1 = old dev file)')
    for r in runs:
        rep.append(f"  {r['name']}: {r['per']} batches/epoch")
        for d in r['log_dev']:
            tr = [v for x, v in r['log_train'].get('pos', []) if d['epoch'] - 1 <= x < d['epoch']]
            rep.append(f"    ep {d['epoch']:2d}  dev kp {d['kp']:5.1f}  LOO {d['loo']:5.1f}  PA {d['loo_pa']:5.1f}  "
                       f"orient {d['rot_deg']:4.1f}  dir {d['dir_deg']:4.1f}  3DPW {d.get('pw3d_mpjpe', np.nan):5.1f}"
                       + (f"   train pos (end of epoch) {tr[-1]:5.1f}" if tr else ''))
    if a.no_score:
        open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(rep) + '\n')
        print('\n'.join(rep))
        return

    # ---------------------------------------------------------------- checkpoints
    model, body = build_model(), KidBody().to(a.device)
    lim = f'_lim{a.limit}' if a.limit else ''
    dv = KoreaClips(a.dev, 16, 16, flip=False, max_proj_px=1e9, min_ok_frac=0.0,
                    seqs=np.arange(a.limit) if a.limit else None)
    dev_subj = dv.seq_subject.astype(str)
    dev_seqs = dv.seqs
    samples = {}

    def cached(tag, ckpt_path, ds):
        p = os.path.join(a.out, 'cache', f'{tag}{lim}.npz')
        if os.path.exists(p):
            z = np.load(p)
            return {k: z['S_' + k] for k in METRICS}, {k: z['N_' + k] for k in METRICS}
        t = time.time()
        load_ckpt(model, ckpt_path, a.device)
        S, N = score(model, body, ds, a.device, batch=a.batch, workers=a.workers)
        tmp = p[:-4] + '.tmp.npz'                                     # write then rename: a kill never leaves half a file
        np.savez(tmp, **{f'S_{k}': v for k, v in S.items()}, **{f'N_{k}': v for k, v in N.items()})
        os.replace(tmp, p)
        print(f'  scored {tag}: {len(ds)} clips, {time.time() - t:.0f}s', flush=True)
        return S, N

    want = set(int(x) for x in a.epochs.split(',')) if a.epochs else None
    for r in runs:
        ck = {int(re.search(r'epoch_(\d+)\.bin', p).group(1)): p for p in glob.glob(os.path.join(r['dir'], 'epoch_*.bin'))}
        ck = {e: p for e, p in sorted(ck.items()) if want is None or e in want}
        ck = {0: ft.CKPT, **ck}                                           # the released model, the common start
        if os.path.exists(os.path.join(r['dir'], 'best.bin')):
            ck['best'] = os.path.join(r['dir'], 'best.bin')
            r['best_epoch'] = torch.load(ck['best'], map_location='cpu').get('epoch')
        if r['train'] not in samples:
            ids, src = train_sample(r['train'], a.n_gated, a.n_kept)
            if a.limit:
                ids = np.r_[ids[np.isin(ids, np.where(src == 'gated')[0])][:a.limit],
                            ids[np.isin(ids, np.where(src == 'kept')[0])][:a.limit]]
            ds = KoreaClips(r['train'], 16, 16, flip=False, max_proj_px=15.0, min_ok_frac=0.0, seqs=ids)
            samples[r['train']] = (ds, src, os.path.basename(r['train']).replace('.npz', ''))
        tds, tsrc, ttag = samples[r['train']]
        r['dev'], r['trn'], r['tsrc'], r['tseqs'] = {}, {}, tsrc, tds.seqs
        print(f"{r['name']}: checkpoints {list(ck)}; train sample {len(tds.seqs)} seqs "
              f"({', '.join(f'{s} {int((tsrc[tds.seqs] == s).sum())}' for s in ('gated', 'kept'))}) from {ttag}", flush=True)
        for e, p in ck.items():
            if e == 'best' and r.get('best_epoch') in ck:              # best.bin is a copy of that epoch's file
                r['dev'][e], r['trn'][e] = r['dev'][r['best_epoch']], r['trn'][r['best_epoch']]
                continue
            dtag = 'released' if e == 0 else f"{r['name']}_ep{e}"
            r['dev'][e] = cached(f'{dtag}__dev', p, dv)
            r['trn'][e] = cached(f'{dtag}__{ttag}', p, tds)

    # check: our dev scores reproduce the run's own logged numbers (same file only)
    rep += ['', 'CHECK: checkpoint dev scores vs the numbers the run logged (same dev file only)']
    for r in runs if not a.limit else []:
        for d in r['log_dev']:
            if d['epoch'] in r['dev'] and not r['dev_file_note']:
                m = pooled(*r['dev'][d['epoch']], dev_seqs)
                rep.append(f"  {r['name']} ep {d['epoch']}: LOO logged {d['loo']:.2f} / here {m['loo']:.2f}   "
                           f"PA {d['loo_pa']:.2f} / {m['loo_pa']:.2f}   kp {d['kp']:.2f} / {m['kp']:.2f}")

    # table + exact train / dev gap
    rep += ['', 'CHECKPOINTS on the v5 dev file (pooled over every sequence) and on each run\'s training sample',
            '  run        ep   dev: kp    LOO    PA   orient  dir  | train sample: kp    LOO    PA  | gap LOO (dev-train)'
            '  | train LOO gated / kept']
    for r in runs:
        for e in sorted(x for x in r['dev'] if x != 'best') + (['best'] if 'best' in r['dev'] else []):
            m = pooled(*r['dev'][e], dev_seqs)
            S, N = r['trn'][e]
            t = pooled(S, N, r['tseqs'])
            g = pooled(S, N, r['tseqs'][r['tsrc'][r['tseqs']] == 'gated'])['loo']
            kk = r['tseqs'][r['tsrc'][r['tseqs']] == 'kept']
            kv = pooled(S, N, kk)['loo'] if len(kk) else np.nan
            lab = f"{e}" if e != 'best' else f"best({r.get('best_epoch')})"
            rep.append(f"  {r['name']:10s} {lab:>7s}  {m['kp']:5.1f} {m['loo']:6.1f} {m['loo_pa']:5.1f} {m['rot_deg']:6.1f}"
                       f" {m['dir_deg']:5.1f}  |  {t['kp']:5.1f} {t['loo']:6.1f} {t['loo_pa']:5.1f}  |  {m['loo'] - t['loo']:+5.1f}"
                       f"              |  {g:5.1f} / {kv:5.1f}")

    # curves from checkpoints: dev solid, train sample dashed
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, k in zip(axs, ('kp', 'loo', 'loo_pa')):
        for r in runs:
            es = sorted(x for x in r['dev'] if x != 'best')
            ax.plot(es, [pooled(*r['dev'][e], dev_seqs)[k] for e in es], color=r['color'], lw=2, marker='o', ms=5,
                    mec='white', mew=1.5, label=f"{r['name']} dev")
            ax.plot(es, [pooled(*r['trn'][e], r['tseqs'])[k] for e in es], color=r['color'], lw=1.5,
                    ls=(0, (4, 2)), marker='s', ms=4, mec='white', mew=1, label=f"{r['name']} train sample")
        style(ax, LABEL[k].split(' (')[0], 'mm')
    axs[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle('Checkpoints scored on the v5 dev file (solid) and on a fixed sample of each run\'s training data '
                 '(dashed), eval mode, no flip.  Epoch 0 = released model', color=INK2, fontsize=9)
    fig.savefig(os.path.join(a.out, 'curves_ckpt.png'), dpi=130)
    plt.close(fig)

    # kept vs gated in the training sample (runs whose sample has kept sequences)
    kr = [r for r in runs if (r['tsrc'][r['tseqs']] == 'kept').any()]
    if kr:
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        for r in kr:
            es = sorted(x for x in r['trn'] if x != 'best')
            for s, ls, mk in (('gated', '-', 'o'), ('kept', (0, (4, 2)), 's')):
                idx = r['tseqs'][r['tsrc'][r['tseqs']] == s]
                ax.plot(es, [pooled(*r['trn'][e], idx)['loo'] for e in es], color=r['color'], lw=2, ls=ls, marker=mk,
                        ms=5, mec='white', mew=1.5, label=f"{r['name']}: {s} sequences")
        style(ax, 'Training sample, vs LOO: gated vs kept sequences', 'mm')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        fig.savefig(os.path.join(a.out, 'kept_vs_gated.png'), dpi=130)
        plt.close(fig)

    # paired comparison over dev children
    if a.compare:
        (na, ca), (nb, cb) = (x.split(':') for x in a.compare.split(','))
    else:
        (na, ca), (nb, cb) = (runs[0]['name'], 'best'), (runs[1]['name'], 'best')
    R = {r['name']: r for r in runs}
    ka = ca if ca == 'best' else int(ca)
    kb = cb if cb == 'best' else int(cb)
    rep += ['', f'PAIRED COMPARISON on dev: {na} @ {ca}  vs  {nb} @ {cb}   (negative = {na} better)']
    for k in ('loo', 'loo_pa', 'kp', 'rot_deg'):
        A, B = by_child(*R[na]['dev'][ka], dev_subj, k), by_child(*R[nb]['dev'][kb], dev_subj, k)
        kids = sorted(set(A) & set(B))
        sa = np.array([[A[c][0], A[c][1]] for c in kids])
        sb = np.array([[B[c][0], B[c][1]] for c in kids])
        diff = sa[:, 0].sum() / sa[:, 1].sum() - sb[:, 0].sum() / sb[:, 1].sum()
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(a.boot):
            i = rng.integers(0, len(kids), len(kids))
            bs.append(sa[i, 0].sum() / sa[i, 1].sum() - sb[i, 0].sum() / sb[i, 1].sum())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        per_kid = sa[:, 0] / sa[:, 1] - sb[:, 0] / sb[:, 1]
        Sa, Na = R[na]['dev'][ka][0][k], R[na]['dev'][ka][1][k]
        Sb, Nb = R[nb]['dev'][kb][0][k], R[nb]['dev'][kb][1][k]
        v = (Na > 0) & (Nb > 0)
        seq_win = np.mean(Sa[v] / Na[v] < Sb[v] / Nb[v])
        rep.append(f"  {LABEL[k]:32s} diff {diff:+6.2f}  95% CI over children [{lo:+.2f}, {hi:+.2f}]  "
                   f"{na} better for {int((per_kid < 0).sum())}/{len(kids)} children, {100 * seq_win:.0f}% of sequences")
        if k == 'loo':
            fig, ax = plt.subplots(figsize=(7, 0.42 * len(kids) + 1.4), constrained_layout=True)
            order = np.argsort(sa[:, 0] / sa[:, 1])
            ya = (sa[:, 0] / sa[:, 1])[order]
            yb = (sb[:, 0] / sb[:, 1])[order]
            for i in range(len(kids)):
                ax.plot([ya[i], yb[i]], [i, i], color=GRID, lw=2, zorder=1)
            ax.scatter(ya, range(len(kids)), s=55, color=R[na]['color'], edgecolor='white', lw=1.5, zorder=2,
                       label=f'{na} @ {ca}')
            ax.scatter(yb, range(len(kids)), s=55, color=R[nb]['color'], edgecolor='white', lw=1.5, zorder=2,
                       label=f'{nb} @ {cb}')
            ax.set_yticks(range(len(kids)), [kids[i] for i in order])
            style(ax, f'Dev vs LOO per child  (pooled diff {diff:+.2f} mm, 95% CI [{lo:+.2f}, {hi:+.2f}])', None)
            ax.set_xlabel('vs LOO (mm)', color=INK2, fontsize=9)
            ax.grid(True, axis='x', color=GRID)
            ax.grid(False, axis='y')
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='lower right')
            fig.savefig(os.path.join(a.out, 'per_child.png'), dpi=130)
            plt.close(fig)

    open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep))
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
