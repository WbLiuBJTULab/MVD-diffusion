"""Standalone MDM pretraining via cross-view reconstruction.

Trains only the MDM module (no diffusion pipeline). Target modes:

  --target heldout (default)
      Sample 3 views, encode 2 of them, reconstruct the held-out 3rd view's
      200 points (leave-one-out, `rotations` terms per batch).

  --target complete
      Encode K views, reconstruct a recon_points subsample of the COMPLETE
      cloud. Occluded regions cannot be inferred from a single view, so extra
      views carry real evidence.

  --target complement
      Encode K views = anchor + K-1 others and reconstruct only the
      complete-cloud points that are INVISIBLE from the anchor's raw render
      (visibility: min squared distance to the raw 2048-pt render > --vis_tau;
      masks precomputed once per run).

For complete/complement the eval reports CD under 1v={anchor}, 2v={anchor,B},
3v={anchor,B,C} and dup={anchor,anchor} conditions against a FIXED target per
object, plus copy(anchor) and category-mean baselines.

Usage (on the GPU server, from the project root):
    # held-out target
    python tools/pretrain_mdm.py --config configs/mvp_chair_no_jmtp.yaml \
        --dataroot /data/Dataset/MVP/raw --niter 300 --bs 64 --eval_every 20

    # complement target
    python tools/pretrain_mdm.py --config configs/mvp_chair_jmtp1_mdm.yaml \
        --dataroot /data/Dataset/MVP/raw --target complement \
        --niter 300 --bs 64 --eval_every 20

Output: output/mdm_pretrain/<timestamp>/ with mdm_latest.pth, best-by-cd_3v
mdm_pretrained.pth, eval log, and reconstructed clouds per eval in syn/.
Load the result into main training via `mdm.pretrained: <path>`; the recon
head keys are shape-filtered on load if recon_points differs downstream.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.config import load_config, merge_args_into_config
from utils.point_cloud_loss import chamfer_distance
from utils.visualize import export_to_pc_batch
from datasets.data_utils import build_dataset


# ---------------------------------------------------------------------------
# heldout target (original recipe, unchanged)
# ---------------------------------------------------------------------------

def sample_views(partial_point, num_views, device):
    """partial_point [B, V, sv, 3] -> list of num_views tensors [B, 3, sv],
    with per-sample distinct random view indices (mirrors trainer sampling)."""
    B, V = partial_point.shape[0], partial_point.shape[1]
    views = []
    for b in range(B):
        idx = torch.randperm(V)[:num_views]
        views.append(partial_point[b, idx])  # [num_views, sv, 3]
    views = torch.stack(views)  # [B, num_views, sv, 3]
    return [views[:, j].transpose(1, 2).to(device) for j in range(num_views)]


def cross_view_loss(mdm, views, kl_weight):
    """Leave-one-out over the views: encode V-1, reconstruct the held-out one."""
    cd_terms, kl_terms = [], []
    for i in range(len(views)):
        inp = torch.cat([views[j] for j in range(len(views)) if j != i], dim=-1)
        _, kl, _, pred = mdm(inp, with_recon=True)
        cd_terms.append(chamfer_distance(pred, views[i]))
        kl_terms.append(kl)
    cd = torch.stack(cd_terms).mean()
    kl = torch.stack([k.mean() for k in kl_terms]).mean()
    return cd + kl_weight * kl, cd.detach(), kl.detach()


def _test_object_views(dataset, obj_ids, seed=0):
    """Stack 3 randomly chosen views per test object -> [N, 3 views, sv, 3].

    The test split returns ONE view per sample (views are flattened into the
    dataset index), so we group views per object via the raw input array:
    object j owns the consecutive entries [j*max_views, (j+1)*max_views).
    """
    rng = np.random.RandomState(seed)
    views_all = []
    for obj in obj_ids:
        vidx = rng.choice(dataset.max_views, 3, replace=False)
        pcs = [dataset.random_sample(
            dataset.input_data[obj * dataset.max_views + i], dataset.svpoints)
            for i in vidx]
        views_all.append(torch.from_numpy(np.stack(pcs)).float())
    return torch.stack(views_all)


@torch.no_grad()
def evaluate(mdm, dataset, device, mean_cloud, num_objects=64, seed=0):
    mdm.eval()
    rng = np.random.RandomState(seed + 1)
    n_objects = len(dataset) // dataset.max_views
    obj_ids = rng.choice(n_objects, min(num_objects, n_objects), replace=False)
    views_all = _test_object_views(dataset, obj_ids, seed).to(device)

    cd_model, cd_copy, cd_mean, mu_abs, mu_bank = [], [], [], [], []
    for s in range(0, views_all.shape[0], 32):
        v = views_all[s:s + 32]  # [B, 3 views, sv, 3]
        inp = torch.cat([v[:, 0].transpose(1, 2), v[:, 1].transpose(1, 2)], dim=-1)
        target = v[:, 2]  # [B, sv, 3]
        _, _, mu, pred = mdm(inp, with_recon=True)
        cd_model.append(chamfer_distance(pred, target, batch_reduction='none'))
        cd_copy.append(chamfer_distance(v[:, 0], target, batch_reduction='none'))
        mean_batch = mean_cloud.unsqueeze(0).expand(target.shape[0], -1, -1)
        cd_mean.append(chamfer_distance(mean_batch, target, batch_reduction='none'))
        mu_abs.append(mu.abs().mean(dim=-1))
        mu_bank.append(mu)
    mdm.train()
    mu_all = torch.cat(mu_bank)
    half = mu_all.shape[0] // 2
    mu_diff = (mu_all[:half] - mu_all[half:2 * half]).abs().mean()
    return {
        'cd_model': torch.cat(cd_model).mean().item(),
        'cd_copy': torch.cat(cd_copy).mean().item(),
        'cd_mean': torch.cat(cd_mean).mean().item(),
        'mu_abs': torch.cat(mu_abs).mean().item(),
        'mu_diff': mu_diff.item(),
    }


# ---------------------------------------------------------------------------
# complete / complement targets
# ---------------------------------------------------------------------------

@torch.no_grad()
def precompute_invisible_masks(dataset, obj_ids, vis_tau, device, obj_bs=4):
    """For each object, per anchor view: indices of the GT points that are
    INVISIBLE from that view's raw render (min squared distance > vis_tau).

    Uses the raw 2048-pt renders (dataset.input_data), not the 200-pt
    subsamples, so the mask estimates true geometric visibility and does not
    depend on any test-time RNG. Returns list[obj] -> list[view] -> int64
    array of GT indices (possibly empty; callers fall back to the full set).
    """
    mv = dataset.max_views
    out = []
    t0 = time.time()
    for s in range(0, len(obj_ids), obj_bs):
        chunk = list(obj_ids[s:s + obj_bs])
        gt = torch.from_numpy(dataset.gt_data[chunk]).float().to(device)
        flat_idx = (np.asarray(chunk)[:, None] * mv
                    + np.arange(mv)[None, :]).reshape(-1)
        views = torch.from_numpy(dataset.input_data[flat_idx]).float().to(device)
        gt_e = gt[:, None].expand(-1, mv, -1, -1).reshape(
            -1, gt.shape[1], gt.shape[2])
        d = torch.cdist(gt_e, views).square_().min(dim=2).values  # [b*mv, G]
        m = (d > vis_tau).reshape(len(chunk), mv, -1).cpu().numpy()
        for i in range(len(chunk)):
            out.append([np.flatnonzero(m[i, j]) for j in range(mv)])
        if s == 0:
            frac = m.reshape(len(chunk), mv, -1).mean()
            print(f'  mask build: first chunk done, mean invisible fraction '
                  f'= {frac:.3f} (vis_tau={vis_tau})')
    print(f'  mask build: {len(obj_ids)} objects x {mv} views in '
          f'{time.time() - t0:.0f}s')
    return out


def _sample_masked(gt, mask_idx, n_points, rng):
    """Subsample n_points from gt[mask_idx]; fall back to the full cloud when
    the mask is empty, repeat when it is short."""
    if mask_idx.size == 0:
        mask_idx = np.arange(gt.shape[0])
    if mask_idx.size >= n_points:
        sel = mask_idx[rng.choice(mask_idx.size, n_points, replace=False)]
    else:
        sel = mask_idx[rng.choice(mask_idx.size, n_points, replace=True)]
    return gt[sel]


def _subsample_views(dataset, obj_id, view_ids, rng):
    """200-pt subsample of each listed view's raw render -> [len, sv, 3]."""
    pcs = [dataset.random_sample(
        dataset.input_data[obj_id * dataset.max_views + v], dataset.svpoints)
        for v in view_ids]
    return np.stack(pcs)


@torch.no_grad()
def evaluate_v2(mdm, dataset, device, mean_cloud, test_masks, target,
                recon_points, num_objects=64, bs=32):
    """Fixed eval set + fixed targets; CD under 1v/2v/3v/dup view conditions."""
    mdm.eval()
    rng = np.random.RandomState(1234)  # fixed: same objects/views every eval
    mv = dataset.max_views
    n_objects = len(dataset) // mv
    obj_ids = rng.choice(n_objects, min(num_objects, n_objects), replace=False)

    anchors, others = [], []
    for _ in obj_ids:
        a, b, c = rng.choice(mv, 3, replace=False)
        anchors.append(a)
        others.append((b, c))

    # Fixed input subsamples and targets per object: conditions differ ONLY in
    # which views the encoder sees.
    subs = []      # per obj: dict view -> [sv, 3]
    targets = []
    for i, o in enumerate(obj_ids):
        a = anchors[i]
        views = {a: _subsample_views(dataset, o, [a], rng)[0]}
        for v in others[i]:
            views[v] = _subsample_views(dataset, o, [v], rng)[0]
        subs.append(views)
        gt = dataset.gt_data[o]
        if target == 'complement':
            tgt = _sample_masked(gt, test_masks[o][a], recon_points, rng)
        else:  # complete
            idx = rng.choice(gt.shape[0], recon_points,
                             replace=gt.shape[0] < recon_points)
            tgt = gt[idx]
        targets.append(tgt)
    targets = torch.from_numpy(np.stack(targets)).float().to(device)

    conds = {
        '1v': lambda i: [anchors[i]],
        '2v': lambda i: [anchors[i], others[i][0]],
        '3v': lambda i: [anchors[i], others[i][0], others[i][1]],
        'dup': lambda i: [anchors[i], anchors[i]],
    }
    results = {}
    for name, pick in conds.items():
        cds, mu_abs, mu_bank = [], [], []
        for s in range(0, len(obj_ids), bs):
            chunk = range(s, min(s + bs, len(obj_ids)))
            inp = np.stack([np.concatenate([subs[i][v] for v in pick(i)],
                                           axis=0) for i in chunk])
            inp = torch.from_numpy(inp).float().transpose(1, 2).to(device)
            _, _, mu, pred = mdm(inp, with_recon=True)
            cds.append(chamfer_distance(pred, targets[s:s + bs],
                                        batch_reduction='none'))
            mu_abs.append(mu.abs().mean(dim=-1))
            mu_bank.append(mu)
        results[f'cd_{name}'] = torch.cat(cds).mean().item()
        if name == '3v':
            results['mu_abs'] = torch.cat(mu_abs).mean().item()
            mu_all = torch.cat(mu_bank)
            half = mu_all.shape[0] // 2
            results['mu_diff'] = (
                mu_all[:half] - mu_all[half:2 * half]).abs().mean().item()

    copy_cds, mean_cds = [], []
    for s in range(0, len(obj_ids), bs):
        chunk = range(s, min(s + bs, len(obj_ids)))
        anchor_pc = torch.from_numpy(
            np.stack([subs[i][anchors[i]] for i in chunk])).float().to(device)
        copy_cds.append(chamfer_distance(anchor_pc, targets[s:s + bs],
                                         batch_reduction='none'))
        mean_batch = mean_cloud.unsqueeze(0).expand(len(list(chunk)), -1, -1)
        mean_cds.append(chamfer_distance(mean_batch, targets[s:s + bs],
                                         batch_reduction='none'))
    results['cd_copy'] = torch.cat(copy_cds).mean().item()
    results['cd_mean'] = torch.cat(mean_cds).mean().item()
    mdm.train()
    return results, subs, targets, obj_ids, anchors, others


def build_mean_cloud(train_dataset, n_points, max_objects=512):
    """Category mean cloud with n_points points (baseline for the target)."""
    acc, n = None, 0
    n_obj = len(train_dataset) // train_dataset.max_views
    for o in range(min(n_obj, max_objects)):
        gt = train_dataset.gt_data[o]
        sel = np.random.permutation(gt.shape[0])[:n_points]
        pts = gt[sel]
        acc = pts if acc is None else acc + pts
        n += 1
    return torch.from_numpy(acc / n).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/mvp_chair_no_jmtp.yaml')
    parser.add_argument('--dataroot')
    parser.add_argument('--category', default=None,
                        help="override data.category, e.g. 'all' for "
                             'cross-category pretraining (weakens the '
                             'single-category shape prior)')
    parser.add_argument('--niter', type=int, default=300)
    parser.add_argument('--bs', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--eval_every', type=int, default=20)
    parser.add_argument('--out', default='')
    parser.add_argument('--target', default='heldout',
                        choices=['heldout', 'complete', 'complement'],
                        help='reconstruction target (see module docstring)')
    parser.add_argument('--recon_points', type=int, default=0,
                        help='target cloud size; 0 = auto (heldout: svpoints, '
                             'complete: 1024, complement: 512)')
    parser.add_argument('--vis_tau', type=float, default=0.001,
                        help='squared-distance visibility radius for the '
                             'complement target')
    parser.add_argument('--latent_multiplier', type=int, default=None,
                        help='override mdm.latent_multiplier (latent dim = '
                             'views x multiplier)')
    parser.add_argument('--mdm_multiplier', type=float, default=None,
                        help='override mdm.multiplier (decoder feature map '
                             'length = multiplier x svpoints)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)
    if args.latent_multiplier is not None:
        cfg.mdm.latent_multiplier = args.latent_multiplier
    if args.mdm_multiplier is not None:
        cfg.mdm.multiplier = args.mdm_multiplier
    vae_cfg = cfg.mdm.vae
    kl_weight = vae_cfg.get('kl_weight', 0.001)
    warmup_start = vae_cfg.get('kl_warmup_start', 0)
    warmup_ramp = vae_cfg.get('kl_warmup_ramp', 0)

    recon_points = args.recon_points or {
        'heldout': cfg.data.svpoints, 'complete': 1024, 'complement': 512,
    }[args.target]

    ts = time.strftime('%Y-%m-%d-%H-%M-%S')
    out_dir = args.out or os.path.join('output', 'mdm_pretrain', ts)
    os.makedirs(os.path.join(out_dir, 'syn'), exist_ok=True)

    # Tee stdout/stderr into <out_dir>/log.txt.
    class _Tee:
        def __init__(self, path):
            self._f = open(path, 'w', encoding='utf-8')

        def write(self, s):
            sys.__stdout__.write(s)
            self._f.write(s)
            self._f.flush()  # keep log.txt tail-able in real time

        def flush(self):
            sys.__stdout__.flush()
            self._f.flush()

    sys.stdout = _Tee(os.path.join(out_dir, 'log.txt'))
    sys.stderr = sys.stdout

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Force-build the recon head regardless of the config's recon_loss toggle.
    from model.factory import build_latent_module
    vae_cfg.setdefault('recon_loss', {})['enabled'] = True
    vae_cfg['recon_points'] = recon_points
    mdm = build_latent_module(cfg).to(device)
    print(f'MDM params: {sum(p.numel() for p in mdm.parameters()) / 1e6:.2f}M '
          f'(latent={cfg.mdm.views * cfg.mdm.latent_multiplier}, '
          f'feat_map={vae_cfg.get("output_channels", 64)}x'
          f'{int(cfg.mdm.multiplier * cfg.data.svpoints)}, '
          f'recon_points={recon_points}, target={args.target})')

    train_dataset = build_dataset(cfg, split='train')
    test_dataset = build_dataset(cfg, split='test')
    mv = train_dataset.max_views

    # Category mean cloud for the mean-shape baseline (target-sized).
    mean_n = cfg.data.svpoints if args.target == 'heldout' else recon_points
    mean_cloud = build_mean_cloud(train_dataset, mean_n).to(device)

    optimizer = torch.optim.Adam(mdm.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.998)

    print(f'output: {out_dir} | kl_weight={kl_weight} warmup={warmup_start}+{warmup_start and warmup_ramp}')

    # ------------------------------------------------------------------
    # heldout: original training loop (train-loader driven, leave-one-out)
    # ------------------------------------------------------------------
    if args.target == 'heldout':
        train_loader = DataLoader(train_dataset, batch_size=args.bs,
                                  shuffle=True, num_workers=args.workers,
                                  drop_last=True)
        best_cd = float('inf')
        for epoch in range(args.niter):
            if epoch < warmup_start:
                kl_scale = 0.0
            elif warmup_ramp > 0:
                kl_scale = min(1.0, (epoch - warmup_start) / warmup_ramp)
            else:
                kl_scale = 1.0

            for data in train_loader:
                views = sample_views(data['partial_point'], cfg.mdm.views, device)
                loss, cd, kl = cross_view_loss(mdm, views, kl_weight * kl_scale)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()

            if (epoch + 1) % 10 == 0:
                print(f'[{epoch + 1}/{args.niter}] loss={loss.item():.5f} '
                      f'cd={cd.item():.5f} kl={kl.item():.2f} (kl_scale={kl_scale:.2f})')

            if (epoch + 1) % args.eval_every == 0 or epoch == args.niter - 1:
                stats = evaluate(mdm, test_dataset, device, mean_cloud,
                                 seed=epoch + 1)
                print(f'  eval@{epoch + 1}: cd_model={stats["cd_model"]:.5f} '
                      f'| cd_copy={stats["cd_copy"]:.5f} cd_mean={stats["cd_mean"]:.5f} '
                      f'| |mu|={stats["mu_abs"]:.4f} mu_diff={stats["mu_diff"]:.4f}')
                ok = stats['cd_model'] < min(stats['cd_copy'], stats['cd_mean'])
                print(f'  -> beats both baselines: {ok}')

                state = {'mdm_state': mdm.state_dict(), 'epoch': epoch,
                         'test_cd': stats['cd_model']}
                torch.save(state, os.path.join(out_dir, 'mdm_latest.pth'))
                if stats['cd_model'] < best_cd:
                    best_cd = stats['cd_model']
                    torch.save(state, os.path.join(out_dir, 'mdm_pretrained.pth'))

                # A few reconstructed held-out views for visual inspection.
                views_all = _test_object_views(
                    test_dataset, list(range(8)), seed=epoch + 1).to(device)
                with torch.no_grad():
                    _, _, _, pred = mdm(
                        torch.cat([views_all[:, 0].transpose(1, 2),
                                   views_all[:, 1].transpose(1, 2)], dim=-1),
                        with_recon=True)
                export_to_pc_batch(
                    os.path.join(out_dir, 'syn', f'recon_e{epoch + 1}'),
                    pred.detach().cpu().numpy()[:8])
                export_to_pc_batch(
                    os.path.join(out_dir, 'syn', f'target_e{epoch + 1}'),
                    views_all[:, 2].detach().cpu().numpy()[:8])

        print(f'done. best test CD = {best_cd:.5f}; checkpoints in {out_dir}')
        return

    # ------------------------------------------------------------------
    # complete / complement: object-driven sampling, anchor-relative target
    # ------------------------------------------------------------------
    n_train_obj = len(train_dataset) // mv
    n_test_obj = len(test_dataset) // mv
    train_masks = test_masks = None
    if args.target == 'complement':
        print('precomputing anchor-visibility masks (train) ...')
        train_masks = precompute_invisible_masks(
            train_dataset, range(n_train_obj), args.vis_tau, device)
        print('precomputing anchor-visibility masks (test) ...')
        test_masks = precompute_invisible_masks(
            test_dataset, range(n_test_obj), args.vis_tau, device)

    steps_per_epoch = max(1, n_train_obj * mv // args.bs)
    rng = np.random.RandomState(int(time.time()) % 2**31)
    k_views = cfg.mdm.views
    best_cd = float('inf')
    for epoch in range(args.niter):
        if epoch < warmup_start:
            kl_scale = 0.0
        elif warmup_ramp > 0:
            kl_scale = min(1.0, (epoch - warmup_start) / warmup_ramp)
        else:
            kl_scale = 1.0

        ep_loss, ep_cd, ep_kl, nb = 0.0, 0.0, 0.0, 0
        for _ in range(steps_per_epoch):
            obj_ids = rng.randint(0, n_train_obj, size=args.bs)
            anchors = rng.randint(0, mv, size=args.bs)
            inps, tgts = [], []
            for b in range(args.bs):
                o, a = int(obj_ids[b]), int(anchors[b])
                rest = rng.choice([v for v in range(mv) if v != a],
                                  k_views - 1, replace=False)
                inps.append(_subsample_views(
                    train_dataset, o, [a] + list(rest), rng).reshape(-1, 3))
                gt = train_dataset.gt_data[o]
                if args.target == 'complement':
                    tgts.append(_sample_masked(gt, train_masks[o][a],
                                               recon_points, rng))
                else:
                    idx = rng.choice(gt.shape[0], recon_points,
                                     replace=gt.shape[0] < recon_points)
                    tgts.append(gt[idx])
            inp = torch.from_numpy(np.stack(inps)).float()
            inp = inp.transpose(1, 2).to(device)  # [B, 3, K*sv]
            tgt = torch.from_numpy(np.stack(tgts)).float().to(device)

            _, kl, _, pred = mdm(inp, with_recon=True)
            cd = chamfer_distance(pred, tgt)
            loss = cd + kl_weight * kl_scale * kl.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            ep_cd += cd.item()
            ep_kl += kl.mean().item()
            nb += 1
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f'[{epoch + 1}/{args.niter}] loss={ep_loss / nb:.5f} '
                  f'cd={ep_cd / nb:.5f} kl={ep_kl / nb:.2f} '
                  f'(kl_scale={kl_scale:.2f})')

        if (epoch + 1) % args.eval_every == 0 or epoch == args.niter - 1:
            stats, subs, targets, ev_objs, ev_anchors, ev_others = evaluate_v2(
                mdm, test_dataset, device, mean_cloud, test_masks,
                args.target, recon_points)
            incr = stats['cd_1v'] - stats['cd_3v']
            rel = incr / max(stats['cd_1v'], 1e-12)
            print(f'  eval@{epoch + 1}: cd_1v={stats["cd_1v"]:.5f} '
                  f'cd_2v={stats["cd_2v"]:.5f} cd_3v={stats["cd_3v"]:.5f} '
                  f'cd_dup={stats["cd_dup"]:.5f} '
                  f'| copy={stats["cd_copy"]:.5f} mean={stats["cd_mean"]:.5f} '
                  f'| |mu|={stats["mu_abs"]:.4f} mu_diff={stats["mu_diff"]:.4f}')
            print(f'  -> dependency increment (1v-3v) = {incr:+.5f} '
                  f'({rel:+.1%}); dup-1v = {stats["cd_dup"] - stats["cd_1v"]:+.5f}; '
                  f'dependency PRESENT: {incr > 0 and rel > 0.02}')

            state = {'mdm_state': mdm.state_dict(), 'epoch': epoch,
                     'test_cd': stats['cd_3v'], 'target': args.target,
                     'recon_points': recon_points, 'vis_tau': args.vis_tau}
            torch.save(state, os.path.join(out_dir, 'mdm_latest.pth'))
            if stats['cd_3v'] < best_cd:
                best_cd = stats['cd_3v']
                torch.save(state, os.path.join(out_dir, 'mdm_pretrained.pth'))

            with torch.no_grad():
                mdm.eval()
                vis_inp = np.stack([np.concatenate(
                    [subs[i][ev_anchors[i]], subs[i][ev_others[i][0]],
                     subs[i][ev_others[i][1]]], axis=0)
                    for i in range(min(8, len(ev_objs)))])
                vis_inp = torch.from_numpy(vis_inp).float()
                _, _, _, vis_pred = mdm(vis_inp.transpose(1, 2).to(device),
                                        with_recon=True)
                mdm.train()
            export_to_pc_batch(
                os.path.join(out_dir, 'syn', f'recon_e{epoch + 1}'),
                vis_pred.detach().cpu().numpy())
            export_to_pc_batch(
                os.path.join(out_dir, 'syn', f'target_e{epoch + 1}'),
                targets.detach().cpu().numpy()[:8])

    print(f'done. best test CD (3v) = {best_cd:.5f}; checkpoints in {out_dir}')


if __name__ == '__main__':
    main()
