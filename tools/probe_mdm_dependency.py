"""MDM dependency probe: does the latent code carry cross-view dependency,
or is it just a per-view shape prior averaged over the input views?

Loads a trained MDM (from a standalone pretraining checkpoint or from a full
task checkpoint) and evaluates leave-one-out cross-view reconstruction on the
test split under controlled input conditions:

  1view   [A]          -> reconstruct held-out view T   (single-view prior)
  2view   [A,B]        -> reconstruct T                 (trained condition)
  3view   [A,B,C]      -> reconstruct T                 (view-count scaling)
  dup     [A,A]        -> reconstruct T                 (duplication control)
  foreign [A,B']       -> reconstruct T / T'            (B' from ANOTHER object)
  noise   [A,eps]      -> reconstruct T                 (corruption control)

Works with both recon-head generations: z-reading and feature-reading.

Usage (on the GPU server, from the project root):
    python tools/probe_mdm_dependency.py \
        --config configs/mvp_chair_jmtp1_mdm.yaml \
        --dataroot /data/Dataset/MVP/raw \
        --model output/mvp_chair_jmtp1_mdm/<timestamp>/latest.pth
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.config import load_config, merge_args_into_config
from utils.point_cloud_loss import chamfer_distance
from utils.visualize import export_to_pc_batch
from datasets.data_utils import build_dataset


def extract_mdm_state(path):
    """Return (mdm_state_dict, source_tag) from either checkpoint format."""
    state = torch.load(path, map_location='cpu')
    if 'mdm_state' in state:
        return state['mdm_state'], 'pretrain checkpoint'
    sd = state.get('model_state', state)
    mdm_sd = {}
    for k, v in sd.items():
        if 'mdm_module.' in k:
            nk = k.split('mdm_module.', 1)[1]
            if nk.startswith('module.'):
                nk = nk[len('module.'):]
            mdm_sd[nk] = v
    if not mdm_sd:
        raise KeyError(f'no mdm_module.* keys found in {path}')
    return mdm_sd, 'task checkpoint'


def object_views(dataset, obj_id, num_views, rng):
    """Sample num_views distinct views of one object -> [num_views, sv, 3]."""
    vidx = rng.choice(dataset.max_views, num_views, replace=False)
    pcs = [dataset.random_sample(
        dataset.input_data[obj_id * dataset.max_views + i], dataset.svpoints)
        for i in vidx]
    return torch.from_numpy(np.stack(pcs)).float()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/mvp_chair_jmtp1_mdm.yaml')
    parser.add_argument('--dataroot')
    parser.add_argument('--model', required=True)
    parser.add_argument('--num_objects', type=int, default=150)
    parser.add_argument('--bs', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ts = time.strftime('%Y-%m-%d-%H-%M-%S')
    out_dir = args.out or os.path.join('output', 'probe_mdm', ts)
    os.makedirs(os.path.join(out_dir, 'syn'), exist_ok=True)

    # ---- build MDM with the recon head forced on ---------------------------
    from model.factory import build_latent_module
    cfg.mdm.vae.setdefault('recon_loss', {})['enabled'] = True
    mdm = build_latent_module(cfg).to(device)
    latent_dims = cfg.mdm.views * cfg.mdm.latent_multiplier
    recon_points = cfg.data.svpoints

    mdm_sd, source_tag = extract_mdm_state(args.model)
    head_in = mdm_sd['recon_head.0.weight'].shape[1]
    legacy_z_head = (head_in == latent_dims)
    if legacy_z_head:
        # Rebuild the head from the checkpoint's own weight shapes (older runs
        # used a different MLP layout; linear params sit at even indices).
        idxs = sorted(int(k.split('.')[1]) for k in mdm_sd
                      if k.startswith('recon_head.') and k.endswith('.weight'))
        layers = []
        for j, i in enumerate(idxs):
            w = mdm_sd[f'recon_head.{i}.weight']
            layers.append(nn.Linear(w.shape[1], w.shape[0]))
            if j < len(idxs) - 1:
                layers.append(nn.ReLU())
        mdm.recon_head = nn.Sequential(*layers).to(device)
    mdm.load_state_dict(mdm_sd, strict=True)
    mdm.eval()
    print(f'checkpoint: {args.model} ({source_tag})')
    print(f'recon head: {"legacy z-reading" if legacy_z_head else "feature-reading"} '
          f'(input dim {head_in})')

    def encode_recon(views):
        """views: list of [B, sv, 3] -> pred [B, recon_points, 3], mu [B, D]."""
        x = torch.cat([v.transpose(1, 2) for v in views], dim=-1)  # [B,3,N*sv]
        z, _, mu = mdm.encoder(x)
        feats = mdm.decoder(z)
        src = z if legacy_z_head else feats.reshape(feats.shape[0], -1)
        pred = mdm.recon_head(src).reshape(-1, recon_points, 3)
        return pred, mu

    # ---- data --------------------------------------------------------------
    test_dataset = build_dataset(cfg, split='test')
    n_objects = len(test_dataset) // test_dataset.max_views
    n = min(args.num_objects, n_objects)
    rng = np.random.RandomState(args.seed)
    obj_ids = rng.choice(n_objects, n, replace=False)

    own = torch.stack([object_views(test_dataset, o, 4, rng) for o in obj_ids])
    A, B, C, T = [own[:, j].to(device) for j in range(4)]
    # Foreign pairing: a fixed offset, so no object is paired with itself.
    fperm = (np.arange(n) + 7) % n
    B_f = A[fperm]  # a view of the foreign object
    T_f = T[fperm]  # the foreign object's held-out view

    train_dataset = build_dataset(cfg, split='train')
    with torch.no_grad():
        acc, cnt = None, 0
        for data in DataLoader(train_dataset, batch_size=64, num_workers=0):
            cp = data['complete_point']
            sel = torch.randperm(cp.shape[1])[:cfg.data.svpoints]
            acc = cp[:, sel].sum(0) if acc is None else acc + cp[:, sel].sum(0)
            cnt += cp.shape[0]
            if cnt >= 512:
                break
        mean_cloud = (acc / cnt).to(device)  # [sv, 3]

    # ---- evaluate conditions ------------------------------------------------
    conds = ['1view', '2view', '3view', 'dup', 'foreign', 'noise']
    cds = {k: [] for k in conds}
    cds_foreign_Tf, cd_copy, cd_mean = [], [], []
    mu_bank, mu_abs = [], []
    saved_ply = False
    for s in range(0, n, args.bs):
        sl = slice(s, min(s + args.bs, n))
        a, b, c, t = A[sl], B[sl], C[sl], T[sl]
        bf, tf = B_f[sl], T_f[sl]
        inputs = {
            '1view': [a],
            '2view': [a, b],
            '3view': [a, b, c],
            'dup': [a, a],
            'foreign': [a, bf],
            'noise': [a, torch.randn_like(a)],
        }
        preds = {}
        for k, views in inputs.items():
            pred, mu = encode_recon(views)
            preds[k] = pred
            cds[k].append(chamfer_distance(pred, t, batch_reduction='none'))
            if k == '2view':
                mu_bank.append(mu)
                mu_abs.append(mu.abs().mean(dim=-1))
        cds_foreign_Tf.append(
            chamfer_distance(preds['foreign'], tf, batch_reduction='none'))
        cd_copy.append(chamfer_distance(a, t, batch_reduction='none'))
        mb = mean_cloud.unsqueeze(0).expand(t.shape[0], -1, -1)
        cd_mean.append(chamfer_distance(mb, t, batch_reduction='none'))

        if not saved_ply:
            export_to_pc_batch(os.path.join(out_dir, 'syn', 'pred_2view'),
                               preds['2view'].cpu().numpy()[:8])
            export_to_pc_batch(os.path.join(out_dir, 'syn', 'pred_foreign'),
                               preds['foreign'].cpu().numpy()[:8])
            export_to_pc_batch(os.path.join(out_dir, 'syn', 'target_own'),
                               t.cpu().numpy()[:8])
            export_to_pc_batch(os.path.join(out_dir, 'syn', 'target_foreign'),
                               tf.cpu().numpy()[:8])
            saved_ply = True

    r = {k: torch.cat(v).mean().item() for k, v in cds.items()}
    r['foreign_vs_Tf'] = torch.cat(cds_foreign_Tf).mean().item()
    r['copy'] = torch.cat(cd_copy).mean().item()
    r['mean'] = torch.cat(cd_mean).mean().item()
    mu_all = torch.cat(mu_bank)
    half = mu_all.shape[0] // 2
    mu_diff = (mu_all[:half] - mu_all[half:2 * half]).abs().mean().item()
    mu_abs_mean = torch.cat(mu_abs).mean().item()

    inc_12 = r['1view'] - r['2view']
    inc_23 = r['2view'] - r['3view']
    lines = [
        f'MDM dependency probe | {n} test objects | checkpoint: {args.model}',
        f'recon head: {"legacy z-reading" if legacy_z_head else "feature-reading"}',
        '',
        'condition           CD(to own held-out T)',
        f'  1view   [A]       {r["1view"]:.5f}',
        f'  2view   [A,B]     {r["2view"]:.5f}   <- trained condition',
        f'  3view   [A,B,C]   {r["3view"]:.5f}',
        f'  dup     [A,A]     {r["dup"]:.5f}',
        f'  foreign [A,B\']    {r["foreign"]:.5f}   (vs own T)',
        f'  foreign [A,B\']    {r["foreign_vs_Tf"]:.5f}   (vs foreign T\')',
        f'  noise   [A,eps]   {r["noise"]:.5f}',
        f'  baseline copy(A)  {r["copy"]:.5f}',
        f'  baseline mean     {r["mean"]:.5f}',
        '',
        f'|mu| (2view) = {mu_abs_mean:.4f}, cross-object mu diff = {mu_diff:.4f}',
        '',
        'reading:',
        f'  dependency increment (1->2 views): {inc_12:+.5f}',
        f'  view-count scaling  (2->3 views):  {inc_23:+.5f}',
        f'  dup - 1view:                       {r["dup"] - r["1view"]:+.5f}',
        '  * increment ~ 0 and dup ~ 1view  => z is a single-view shape prior;',
        '    the cross-view dependency claim is NOT supported by this model.',
        '  * increment clearly > 0          => the second view adds real',
        '    information beyond a single-view prior (dependency exists).',
        f'  foreign selectivity: own T {r["foreign"]:.5f} vs foreign T\' '
        f'{r["foreign_vs_Tf"]:.5f}',
        '  * own << foreign  => encoder anchors on mutually-consistent content.',
        '  * pred drifts toward foreign T\' => z blends per-view priors.',
        '',
        f'PLY dumps for eyeballing: {out_dir}/syn/ '
        '(pred_2view / pred_foreign / target_own / target_foreign)',
    ]
    report = '\n'.join(lines)
    print(report)
    with open(os.path.join(out_dir, 'results.txt'), 'w') as f:
        f.write(report + '\n')
    print(f'\nwritten to {out_dir}/results.txt')


if __name__ == '__main__':
    main()
