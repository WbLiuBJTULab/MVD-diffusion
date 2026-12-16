"""Export V3 (latent swap / interpolation) and V4 F-score data.

Outputs (copy back to visualization/output/data/mdm_export/):

  v4_metrics_fscore.pth  CD + F-score@0.001 under 1v/2v/3v/dup conditions
                         (complement target, anchor-relative)
  v3_swap.pth            2x2 grid of completions from the task model
                         (jmtp1_mdm_v3): observation (JMTP anchor) from object X,
                         MDM features encoded from object Y's views, for
                         X,Y in {A,B}; includes GTs, anchors and CD/F-score
  v3_interp.pth          7 completions with the observation fixed to A's anchor
                         and the MDM latent interpolated mu_A -> mu_B

Default object pair: the two test chairs with the largest mutual Chamfer
distance (auto-detected); override with --obj_a/--obj_b.

Usage (GPU server, from the project root; one GPU, no side effects):
    python tools/export_ch3_v3.py --dataroot /data/Dataset/MVP/raw
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

from utils.config import load_config, merge_args_into_config
from utils.point_cloud_loss import chamfer_distance
from datasets.data_utils import build_dataset

F_THRESHOLD = 0.001  # squared-distance threshold, same as metrics tables


def fscore_sq(pred, tgt, threshold=F_THRESHOLD):
    """Per-sample F-score from squared cdist; pred/tgt [B, N, 3]."""
    d = torch.cdist(pred.float(), tgt.float()).square_()
    p1 = (d.min(dim=2).values < threshold).float().mean(dim=1)
    p2 = (d.min(dim=1).values < threshold).float().mean(dim=1)
    f = 2 * p1 * p2 / (p1 + p2)
    f[torch.isnan(f)] = 0
    return f


# ---------------------------------------------------------------------------
# Part A: CD + F-score under 1v/2v/3v/dup (pretrain checkpoint, complement target)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_part_a(args, device):
    from model.factory import build_latent_module
    from pretrain_mdm import (precompute_invisible_masks, _sample_masked,
                              _subsample_views)

    cfg = load_config('configs/mvp_chair_jmtp1_mdm.yaml')
    cfg = merge_args_into_config(cfg, args)
    cfg.data.category = 'all'
    cfg.mdm.latent_multiplier = 80
    cfg.mdm.multiplier = 1.0
    cfg.mdm.vae.setdefault('recon_loss', {})['enabled'] = True
    cfg.mdm.vae['recon_points'] = 512

    mdm = build_latent_module(cfg).to(device).eval()
    state = torch.load(args.pretrain_ckpt, map_location='cpu')
    mdm.load_state_dict(state['mdm_state'], strict=True)
    print(f'[A] pretrain checkpoint: {args.pretrain_ckpt}')

    ds = build_dataset(cfg, split='test')
    np.random.seed(args.seed)  # dataset.random_sample uses the global RNG
    mv = ds.max_views
    n_objects = len(ds) // mv
    rng = np.random.RandomState(1234)  # fixed seed
    obj_ids = rng.choice(n_objects,
                         min(args.fscore_objects, n_objects), replace=False)
    anchors, others = [], []
    for _ in obj_ids:
        a, b, c = rng.choice(mv, 3, replace=False)
        anchors.append(a)
        others.append((b, c))

    masks = precompute_invisible_masks(ds, obj_ids, args.vis_tau, device)
    subs, targets = [], []
    for i, o in enumerate(obj_ids):
        a = anchors[i]
        views = {a: _subsample_views(ds, o, [a], rng)[0]}
        for v in others[i]:
            views[v] = _subsample_views(ds, o, [v], rng)[0]
        subs.append(views)
        targets.append(_sample_masked(ds.gt_data[o], masks[i][a], 512, rng))
    targets = torch.from_numpy(np.stack(targets)).float().to(device)

    conds = {
        '1v': lambda i: [anchors[i]],
        '2v': lambda i: [anchors[i], others[i][0]],
        '3v': lambda i: [anchors[i], others[i][0], others[i][1]],
        'dup': lambda i: [anchors[i], anchors[i]],
    }
    out = {}
    for name, pick in conds.items():
        cds, fss = [], []
        for s in range(0, len(obj_ids), 32):
            chunk = range(s, min(s + 32, len(obj_ids)))
            inp = np.stack([np.concatenate([subs[i][v] for v in pick(i)],
                                           axis=0) for i in chunk])
            inp = torch.from_numpy(inp).float().transpose(1, 2).to(device)
            _, _, _, pred = mdm(inp, with_recon=True)
            tgt = targets[s:s + 32]
            cds.append(chamfer_distance(pred, tgt, batch_reduction='none'))
            fss.append(fscore_sq(pred, tgt))
        cd, fs = torch.cat(cds), torch.cat(fss)
        out[name] = {'cd': cd.cpu(), 'fscore': fs.cpu()}
        print(f'[A] {name}: CD {cd.mean():.5f}  F@{F_THRESHOLD} {fs.mean():.4f}')

    path = os.path.join(args.out, 'v4_metrics_fscore.pth')
    torch.save({'conditions': out, 'obj_ids': torch.from_numpy(obj_ids),
                'threshold': F_THRESHOLD}, path)
    print(f'[A] saved {path}')


# ---------------------------------------------------------------------------
# Parts B/C: task model -- latent swap and interpolation
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_task_model(args, device):
    from model.factory import build_diffusion_pipeline
    from utils.diffusion_utils import get_betas

    cfg = load_config(args.task_config)
    cfg = merge_args_into_config(cfg, args)
    betas = get_betas(cfg.diffusion.schedule_type, cfg.diffusion.beta_start,
                      cfg.diffusion.beta_end, cfg.diffusion.time_num)
    model = build_diffusion_pipeline(cfg, betas).to(device)
    model.multi_gpu_wrapper(lambda m: nn.parallel.DataParallel(m))
    model.eval()
    state = torch.load(args.task_ckpt, map_location='cpu')
    model.load_state_dict(state['model_state'], strict=False)
    print(f'[B/C] task checkpoint: {args.task_ckpt}')
    return cfg, model


@torch.no_grad()
def complete_with(model, cfg, partial_view, mdm_features, device, steps):
    """One completion: JMTP anchor view + fixed MDM features -> [1, 3, 2048]."""
    partial_views = [partial_view]
    noise_shape = (1, 3, model.layout.noise_length)

    def denoise_fn(x_t, t_):
        return model._denoise(x_t, t_, partial_views, None,
                              mdm_features=mdm_features)

    gen = model.diffusion.ddim_sample_loop(
        denoise_fn=denoise_fn, shape=noise_shape, device=device, steps=steps,
        eta=cfg.diffusion.get('ddim_eta', 0.0), noise_fn=torch.randn,
        clip_denoised=cfg.test.get('clip_denoised', True))
    recon = torch.cat([partial_view, gen], dim=-1)  # partial_set concat
    return recon.transpose(1, 2).contiguous()  # [1, 2048, 3] (points-first)


@torch.no_grad()
def encode_features(model, views_cat, use_mu=True):
    """views_cat [1, 3, 3*sv] -> (features [1, C, L], mu [1, D])."""
    features, _, mu = model.mdm_module(views_cat, use_mu=use_mu)
    return features, mu


def pick_objects(ds, args, device):
    """Two chairs with maximal GT Chamfer distance (or user override)."""
    n_objects = len(ds) // ds.max_views
    if args.obj_a >= 0 and args.obj_b >= 0:
        return args.obj_a, args.obj_b
    rng = np.random.RandomState(args.seed)
    pool = rng.choice(n_objects, min(args.pair_pool, n_objects),
                      replace=False)
    gt = torch.from_numpy(ds.gt_data[pool][:, :512]).float().to(device)
    n = len(pool)
    cd = torch.zeros(n, n)
    for i in range(n):
        d = torch.cdist(gt[i:i + 1], gt).square_().squeeze(0)  # [n, 512, 512]
        cd[i] = d.min(dim=2).values.mean(dim=1) + d.min(dim=1).values.mean(dim=1)
    cd_np = cd.numpy()
    np.fill_diagonal(cd_np, -1.0)
    i, j = np.unravel_index(cd_np.argmax(), cd_np.shape)
    print(f'[B/C] auto pair from pool of {n}: '
          f'objects {pool[i]} and {pool[j]} (CD {cd_np[i, j]:.4f})')
    return int(pool[i]), int(pool[j])


def object_views(ds, obj_id, view_ids, sv):
    pcs = [ds.random_sample(ds.input_data[obj_id * ds.max_views + v], sv)
           for v in view_ids]
    return np.stack(pcs)  # [k, sv, 3]


@torch.no_grad()
def run_parts_bc(args, device):
    cfg, model = build_task_model(args, device)
    ds = build_dataset(cfg, split='test')
    sv = cfg.data.svpoints
    steps = cfg.diffusion.get('ddim_steps', 100)
    np.random.seed(args.seed)

    obj_a, obj_b = pick_objects(ds, args, device)
    view_triplet = [0, 8, 16]  # anchor + uniform fill, mv-protocol style
    views = {}
    for name, o in (('A', obj_a), ('B', obj_b)):
        views[name] = object_views(ds, o, view_triplet, sv)  # [3, sv, 3]
    gts = {k: torch.from_numpy(ds.gt_data[o]).float().to(device).unsqueeze(0)
           for k, o in (('A', obj_a), ('B', obj_b))}

    def tensors(name):
        v = torch.from_numpy(views[name]).float().to(device)  # [3, sv, 3]
        anchor = v[0:1].transpose(1, 2).contiguous()          # [1, 3, sv]
        # [views, sv, xyz] -> [1, xyz, views*sv]: permute, NOT transpose+reshape
        cat = v.permute(2, 0, 1).reshape(1, 3, -1).contiguous()
        return anchor, cat

    anchors, feats, mus = {}, {}, {}
    for name in ('A', 'B'):
        anchor, cat = tensors(name)
        anchors[name] = anchor
        feats[name], mus[name] = encode_features(model, cat)

    # ---- Part B: 2x2 swap ---------------------------------------------------
    cells, metrics = {}, {}
    for obs in ('A', 'B'):
        for src in ('A', 'B'):
            recon = complete_with(model, cfg, anchors[obs], feats[src],
                                  device, steps)
            key = f'obs{obs}_mdm{src}'
            cells[key] = recon.cpu()
            m = {}
            for gt_name in ('A', 'B'):
                gt = gts[gt_name]
                m[f'cd_gt{gt_name}'] = chamfer_distance(
                    recon, gt, batch_reduction='none').item()
                m[f'f_gt{gt_name}'] = fscore_sq(recon, gt).item()
            metrics[key] = m
            print(f'[B] {key}: ' + '  '.join(f'{k}={v:.4f}'
                                             for k, v in m.items()))

    path = os.path.join(args.out, 'v3_swap.pth')
    torch.save({'cells': cells, 'metrics': metrics,
                'anchors': {k: v.cpu().transpose(1, 2)
                            for k, v in anchors.items()},
                'gts': {k: v.cpu() for k, v in gts.items()},
                'obj_ids': {'A': obj_a, 'B': obj_b},
                'view_triplet': view_triplet}, path)
    print(f'[B] saved {path}')

    # ---- Part C: interpolation ----------------------------------------------
    ts = np.linspace(0.0, 1.0, args.interp_frames)
    decoder = model.mdm_module.module.decoder  # unwrap DataParallel
    frames, frame_metrics = [], []
    for t in ts:
        z = (1 - t) * mus['A'] + t * mus['B']
        recon = complete_with(model, cfg, anchors['A'], decoder(z),
                              device, steps)
        frames.append(recon.cpu())
        m = {}
        for gt_name in ('A', 'B'):
            gt = gts[gt_name]
            m[f'cd_gt{gt_name}'] = chamfer_distance(
                recon, gt, batch_reduction='none').item()
            m[f'f_gt{gt_name}'] = fscore_sq(recon, gt).item()
        frame_metrics.append(m)
        print(f'[C] t={t:.2f}: cd_A={m["cd_gtA"]:.4f} cd_B={m["cd_gtB"]:.4f}')

    path = os.path.join(args.out, 'v3_interp.pth')
    torch.save({'frames': torch.cat(frames), 'ts': ts.tolist(),
                'frame_metrics': frame_metrics,
                'anchor_A': anchors['A'].cpu().transpose(1, 2),
                'gts': {k: v.cpu() for k, v in gts.items()},
                'obj_ids': {'A': obj_a, 'B': obj_b},
                'view_triplet': view_triplet}, path)
    print(f'[C] saved {path}')


# ---------------------------------------------------------------------------
# Part D: pretrain-side swap/interp
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_part_d(args, device):
    """In the pretrained MDM the reconstruction is a pure function of z, so
    swapping/interpolating mu shows the full causal effect of the latent code."""
    from model.factory import build_latent_module
    from pretrain_mdm import precompute_invisible_masks, _sample_masked

    cfg = load_config('configs/mvp_chair_jmtp1_mdm.yaml')
    cfg = merge_args_into_config(cfg, args)
    cfg.data.category = 'all'
    cfg.mdm.latent_multiplier = 80
    cfg.mdm.multiplier = 1.0
    cfg.mdm.vae.setdefault('recon_loss', {})['enabled'] = True
    cfg.mdm.vae['recon_points'] = 512
    mdm = build_latent_module(cfg).to(device).eval()
    state = torch.load(args.pretrain_ckpt, map_location='cpu')
    mdm.load_state_dict(state['mdm_state'], strict=True)

    ds = build_dataset(cfg, split='test')
    np.random.seed(args.seed)
    labels = np.array(ds.labels)[::ds.max_views][:len(ds) // ds.max_views]
    chair_ids = np.flatnonzero(labels == 3)
    obj_a, obj_b = int(chair_ids[args.chair_a]), int(chair_ids[args.chair_b])
    gt_pair = torch.from_numpy(
        ds.gt_data[[obj_a, obj_b]][:, :512]).float().to(device)
    d = torch.cdist(gt_pair[:1], gt_pair[1:]).square_()[0]
    pair_cd = (d.min(dim=1).values.mean() + d.min(dim=0).values.mean()).item()
    print(f'[D] chairs {args.chair_a}/{args.chair_b} -> all-set objects '
          f'{obj_a}/{obj_b}, pair CD {pair_cd:.4f} (expect ~0.0637)')

    triplet = [0, 8, 16]
    views, mus, preds = {}, {}, {}
    for name, o in (('A', obj_a), ('B', obj_b)):
        v = np.stack([ds.random_sample(
            ds.input_data[o * ds.max_views + i], cfg.data.svpoints)
            for i in triplet])
        views[name] = v
        x = torch.from_numpy(v).float().permute(2, 0, 1).reshape(
            1, 3, -1).to(device)  # [views, sv, xyz] -> [1, xyz, views*sv]
        _, _, mu = mdm.encoder(x)
        mus[name] = mu
        feats = mdm.decoder(mu)
        preds[name] = mdm.recon_head(feats.reshape(1, -1)).reshape(1, 512, 3)

    # complement GTs (trained target) for protocol-correct selectivity
    masks = precompute_invisible_masks(ds, [obj_a, obj_b], args.vis_tau,
                                       device)
    rng = np.random.RandomState(args.seed)
    comp_gts = {}
    for i, (name, o) in enumerate((('A', obj_a), ('B', obj_b))):
        comp_gts[name] = torch.from_numpy(_sample_masked(
            ds.gt_data[o], masks[i][triplet[0]], 512, rng)).float().to(
            device).unsqueeze(0)

    metrics = {}
    for name in ('A', 'B'):
        m = {}
        for gt_name in ('A', 'B'):
            m[f'cd_comp{gt_name}'] = chamfer_distance(
                preds[name], comp_gts[gt_name], batch_reduction='none').item()
            m[f'f_comp{gt_name}'] = fscore_sq(preds[name],
                                              comp_gts[gt_name]).item()
        metrics[name] = m
        print(f'[D] pred(c_{name}): ' + '  '.join(f'{k}={v:.4f}'
                                                  for k, v in m.items()))

    if metrics['A']['cd_compA'] > 0.15 or metrics['B']['cd_compB'] > 0.15:
        print('[D] WARNING: own-complement CD is far above the pretraining-'
              'log range (~0.07-0.09) -- check the encoder input layout '
              '(must be [B, xyz, views*sv]).')

    ts = np.linspace(0.0, 1.0, args.interp_frames)
    frames, frame_metrics = [], []
    for t in ts:
        z = (1 - t) * mus['A'] + t * mus['B']
        pred = mdm.recon_head(mdm.decoder(z).reshape(1, -1)).reshape(1, 512, 3)
        frames.append(pred.cpu())
        m = {}
        for gt_name in ('A', 'B'):
            m[f'cd_comp{gt_name}'] = chamfer_distance(
                pred, comp_gts[gt_name], batch_reduction='none').item()
            m[f'f_comp{gt_name}'] = fscore_sq(pred, comp_gts[gt_name]).item()
        frame_metrics.append(m)
        print(f'[D] t={t:.2f}: cd_A={m["cd_compA"]:.4f} '
              f'cd_B={m["cd_compB"]:.4f}')

    path = os.path.join(args.out, 'v3_pretrain_swap.pth')
    torch.save({'preds': {k: v.cpu() for k, v in preds.items()},
                'interp_frames': torch.cat(frames), 'ts': ts.tolist(),
                'metrics': metrics, 'frame_metrics': frame_metrics,
                'views': {k: torch.from_numpy(v) for k, v in views.items()},
                'gts': {k: torch.from_numpy(ds.gt_data[o]).unsqueeze(0)
                        for k, o in (('A', obj_a), ('B', obj_b))},
                'comp_gts': {k: v.cpu() for k, v in comp_gts.items()},
                'chair_ids': {'A': args.chair_a, 'B': args.chair_b},
                'view_triplet': triplet}, path)
    print(f'[D] saved {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', default='/data/Dataset/MVP/raw')
    parser.add_argument('--pretrain_ckpt',
                        default='output/mdm_pretrain/2026-09-09-14-25-38/'
                                'mdm_pretrained.pth')
    parser.add_argument('--task_config',
                        default='configs/mvp_chair_jmtp1_mdm_v3_ddim.yaml')
    parser.add_argument('--task_ckpt',
                        default='output/mvp_chair_jmtp1_mdm_v3/'
                                '2026-09-09-16-27-35/latest.pth')
    parser.add_argument('--vis_tau', type=float, default=0.001)
    parser.add_argument('--fscore_objects', type=int, default=64)
    parser.add_argument('--obj_a', type=int, default=-1)
    parser.add_argument('--obj_b', type=int, default=-1)
    parser.add_argument('--chair_a', type=int, default=86,
                        help='chair-subset index for Part D (auto pair from '
                             'the task-side run: 86/93)')
    parser.add_argument('--chair_b', type=int, default=93)
    parser.add_argument('--pair_pool', type=int, default=60)
    parser.add_argument('--interp_frames', type=int, default=7)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--skip_fscore', action='store_true')
    parser.add_argument('--skip_v3', action='store_true')
    parser.add_argument('--skip_pretrain_swap', action='store_true')
    parser.add_argument('--out', default='output/mdm_export')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)
    if not args.skip_fscore:
        run_part_a(args, device)
    if not args.skip_v3:
        run_parts_bc(args, device)
    if not args.skip_pretrain_swap:
        run_part_d(args, device)


if __name__ == '__main__':
    main()
