"""Occlusion-split evaluation: is the MDM's gain hiding in invisible regions?

Re-scores saved test outputs per region:

  R1  anchor-visible     GT points near the anchor view's raw render
  R2  fill-only-visible  GT points not near the anchor render but near one of
                         the K-1 fill views' renders
  R3  all-unseen         GT points far from every input view

Visibility is computed against the raw per-view renders (dataset.input_data,
~2048 pts/view), not the 200-pt test-time subsamples, so the masks do not depend
on the RNG state of the original test run.

Inputs are the saved tensors every test run produces:
  <run_dir>/recon_gt.pth      [N, P, 3] or [N, 1, P, 3]
  <run_dir>/ours_results.pth  dict with key 'pc', same sample ordering
Sample i <-> object i//max_views, view i%max_views (test loader is sequential,
shuffle=False), and the multi-view fill rule is view (anchor + j*step) mod
max_views with step = max_views // K.

Metrics per region (squared-distance tau, default 0.001):
  recall_R    fraction of GT points in R with a pred point within tau
  precision_R pred points assigned to R that are within tau of the GT
  F_R         harmonic mean, 0/0 -> 0

Runs on CPU or GPU with plain torch.cdist -- no CUDA extension needed.

Typical usage (server, from the project root):
    python tools/eval_occlusion_split.py \
        --config configs/mvp_chair_jmtp1_mdm.yaml \
        --dataroot /data/Dataset/MVP/raw \
        --run output/test/<train_ts>/<test_ts> --name jmtp1_mdm \
        --run output/test/<train_ts>/<test_ts> --name pure

With >=2 runs a paired per-sample comparison (Wilcoxon signed-rank) of the
first two runs is appended. The GT sets of the runs are verified to coincide
(permutation-identical) before any comparison is reported.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

from utils.config import load_config, merge_args_into_config
from datasets.data_utils import build_dataset

REGIONS = ['R1_anchor_visible', 'R2_fill_only_visible', 'R3_all_unseen']


def _torch_load(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location='cpu')


def load_run(run_dir):
    """-> (gt [N, P, 3], pred [N, P', 3]) with flat per-sample ordering."""
    # tester.py writes the tensors into save_dir, which is <test_dir>/syn.
    if not os.path.exists(os.path.join(run_dir, 'recon_gt.pth')):
        alt = os.path.join(run_dir, 'syn')
        if os.path.exists(os.path.join(alt, 'recon_gt.pth')):
            run_dir = alt
    gt = _torch_load(os.path.join(run_dir, 'recon_gt.pth')).float()
    res = _torch_load(os.path.join(run_dir, 'ours_results.pth'))
    pred = res['pc'].float()
    gt = gt.reshape(-1, *gt.shape[-2:])
    pred = pred.reshape(-1, *pred.shape[-2:])
    assert gt.shape[0] == pred.shape[0], f'{run_dir}: gt/pred sample mismatch'
    return gt, pred


def collect_view_clouds(dataset, n_samples, k_views):
    """Raw render clouds of the protocol views per sample -> [N, K, Pv, 3]."""
    max_views = dataset.max_views
    step = max(1, max_views // k_views)
    clouds = []
    for i in range(n_samples):
        o, v = i // max_views, i % max_views
        per_view = [torch.from_numpy(
            dataset.input_data[o * max_views + (v + j * step) % max_views])
            for j in range(k_views)]
        clouds.append(torch.stack(per_view))
    return torch.stack(clouds).float()  # [N, K, Pv, 3]


@torch.no_grad()
def per_sample_metrics(pred, gt, views, vis_taus, tau, bs, device):
    """One batched pass; distances computed once, masks re-derived per vis_tau.

    Returns dict[vis_tau][region] -> dict of per-sample numpy arrays
    (rec, prec, f, frac, valid).
    """
    n = gt.shape[0]
    store = {vt: {r: {k: [] for k in ('rec', 'prec', 'f', 'frac', 'valid')}
                  for r in REGIONS + ['ALL']} for vt in vis_taus}

    for s in range(0, n, bs):
        g = gt[s:s + bs].to(device)          # [B, G, 3]
        p = pred[s:s + bs].to(device)        # [B, P, 3]
        v = views[s:s + bs].to(device)       # [B, K, Pv, 3]

        d_pg = torch.cdist(p, g).square_()   # [B, P, G]
        d_pred, nn_gt = d_pg.min(dim=2)      # pred -> GT
        d_gt, _ = d_pg.min(dim=1)            # GT -> pred

        d_views = torch.stack([
            torch.cdist(g, v[:, j]).square_().min(dim=2).values
            for j in range(v.shape[1])], dim=1)          # [B, K, G]
        d_anchor = d_views[:, 0]
        d_any = d_views.min(dim=1).values

        hit_pred = d_pred < tau
        hit_gt = d_gt < tau

        for vt in vis_taus:
            m_anchor = d_anchor < vt
            m_any = d_any < vt
            masks = {
                'R1_anchor_visible': m_anchor,
                'R2_fill_only_visible': m_any & ~m_anchor,
                'R3_all_unseen': ~m_any,
                'ALL': torch.ones_like(m_anchor),
            }
            for r, m in masks.items():
                cnt_gt = m.sum(1).float()
                valid_r = cnt_gt > 0
                rec = ((hit_gt & m).sum(1).float() / cnt_gt.clamp(min=1))

                assign = m.gather(1, nn_gt)    # pred points whose NN GT is in R
                cnt_p = assign.sum(1).float()
                valid_p = cnt_p > 0
                prec = ((hit_pred & assign).sum(1).float() / cnt_p.clamp(min=1))

                denom = prec + rec
                f = torch.where(denom > 0, 2 * prec * rec / denom.clamp(min=1e-12),
                                torch.zeros_like(denom))
                st = store[vt][r]
                st['rec'].append(rec.cpu().numpy())
                st['prec'].append(prec.cpu().numpy())
                st['f'].append(f.cpu().numpy())
                st['frac'].append((cnt_gt / g.shape[1]).cpu().numpy())
                st['valid'].append((valid_r & valid_p).cpu().numpy())

    for vt in store:
        for r in store[vt]:
            for k in store[vt][r]:
                store[vt][r][k] = np.concatenate(store[vt][r][k])
    return store


def _mean_valid(arr, valid):
    return float(arr[valid].mean()) if valid.any() else float('nan')


def format_report(names, stores, vis_taus):
    lines = []
    for vt in vis_taus:
        lines.append(f'=== vis_tau = {vt} (squared dist) ===')
        header = f'{"region":<24}' + ''.join(
            f'{n + "_F":>14}{n + "_rec":>14}{n + "_frac":>12}' for n in names)
        lines.append(header)
        for r in REGIONS + ['ALL']:
            row = f'{r:<24}'
            for st in stores:
                m = st[vt][r]
                row += (f'{_mean_valid(m["f"], m["valid"]):>14.4f}'
                        f'{_mean_valid(m["rec"], m["valid"]):>14.4f}'
                        f'{m["frac"].mean():>12.3f}')
            lines.append(row)
        lines.append('')

    if len(stores) >= 2:
        from scipy.stats import wilcoxon
        lines.append(f'=== paired comparison: {names[1]} - {names[0]} '
                     f'(per-sample, Wilcoxon signed-rank) ===')
        for vt in vis_taus:
            lines.append(f'-- vis_tau = {vt} --')
            lines.append(f'{"region":<24}{"dF_mean":>10}{"dF_sem":>10}'
                         f'{"p(F)":>10}{"dRec_mean":>11}{"p(rec)":>10}{"n":>7}')
            for r in REGIONS + ['ALL']:
                a, b = stores[0][vt][r], stores[1][vt][r]
                valid = a['valid'] & b['valid']
                df = b['f'][valid] - a['f'][valid]
                dr = b['rec'][valid] - a['rec'][valid]
                n = int(valid.sum())
                pf = (wilcoxon(df).pvalue if n > 10 and np.any(df != 0)
                      else float('nan'))
                pr = (wilcoxon(dr).pvalue if n > 10 and np.any(dr != 0)
                      else float('nan'))
                lines.append(
                    f'{r:<24}{df.mean():>10.4f}'
                    f'{df.std(ddof=1) / max(np.sqrt(n), 1):>10.4f}'
                    f'{pf:>10.2e}{dr.mean():>11.4f}{pr:>10.2e}{n:>7}')
            lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/mvp_chair_jmtp1_mdm.yaml')
    parser.add_argument('--dataroot')
    parser.add_argument('--run', action='append', required=True,
                        help='test output dir containing recon_gt.pth and '
                             'ours_results.pth; repeat for each run')
    parser.add_argument('--name', action='append', default=None,
                        help='display name per --run (same order)')
    parser.add_argument('--mask_views', type=int, default=3,
                        help='K of the fill protocol defining R1/R2/R3; masks '
                             'are identical for all runs (the MDM run\'s protocol)')
    parser.add_argument('--tau', type=float, default=0.001,
                        help='F-score threshold (squared distance)')
    parser.add_argument('--vis_taus', default='0.0005,0.001,0.002,0.004',
                        help='comma-separated visibility radii (squared dist)')
    parser.add_argument('--bs', type=int, default=8)
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    names = args.name or [f'run{i}' for i in range(len(args.run))]
    assert len(names) == len(args.run), '--name count must match --run count'
    vis_taus = [float(x) for x in args.vis_taus.split(',')]

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)
    dataset = build_dataset(cfg, split='test')
    max_views = dataset.max_views

    runs = [load_run(d) for d in args.run]
    n_samples = runs[0][0].shape[0]
    for d, (gt, pred) in zip(args.run, runs):
        assert gt.shape[0] == n_samples, f'{d}: sample count mismatch'
    assert n_samples % max_views == 0

    # GT sets must coincide across runs (random_sample only permutes the 2048
    # points), otherwise the paired comparison would be meaningless.
    if len(runs) > 1:
        base = runs[0][0]
        for d, (gt, _) in zip(args.run[1:], runs[1:]):
            # Exact pairwise path: the default mm-based cdist has ~1e-3-level
            # numerical noise at zero distance, which would false-positive here.
            chk = torch.cdist(base[:8], gt[:8],
                              compute_mode='donot_use_mm_for_euclid_dist')
            l1 = (chk.min(2).values.mean() + chk.min(1).values.mean()) / 2
            assert l1 < 1e-6, f'GT mismatch between runs ({d}, l1-CD={l1:.2e})'
            print(f'GT alignment check vs {d}: l1-CD={l1:.2e} OK')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device} samples={n_samples} mask_views={args.mask_views} '
          f'step={max(1, max_views // args.mask_views)} vis_taus={vis_taus}')

    print('collecting raw view clouds for visibility masks ...')
    views = collect_view_clouds(dataset, n_samples, args.mask_views)

    stores = []
    for name, (gt, pred) in zip(names, runs):
        t0 = time.time()
        st = per_sample_metrics(pred, gt, views, vis_taus, args.tau,
                                args.bs, device)
        stores.append(st)
        glob = st[vis_taus[0]]['ALL']
        print(f'{name}: done in {time.time() - t0:.0f}s | sanity global F '
              f'(vis_tau={vis_taus[0]}) = '
              f'{_mean_valid(glob["f"], glob["valid"]):.4f}')

    report = format_report(names, stores, vis_taus)
    print('\n' + report)

    out_path = args.out or os.path.join(
        'output', 'occlusion_split',
        time.strftime('%Y-%m-%d-%H-%M-%S') + '.txt')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('runs:\n')
        for n, d in zip(names, args.run):
            f.write(f'  {n}: {d}\n')
        f.write(f'mask_views={args.mask_views} tau={args.tau}\n\n')
        f.write(report)
    print(f'\nreport written to {out_path}')


if __name__ == '__main__':
    main()
