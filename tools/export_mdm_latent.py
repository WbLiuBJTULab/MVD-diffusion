"""Export MDM latent codes (mu) for the dependency visualizations.

Produces two small .pth files (copy back to visualization/output/data/):

  v1_mu_test.pth     mu_trained [1200, D], mu_random [1200, D] (random-init
                     encoder), labels [1200], views [1200, 3], categories
  v2_mu_combos.pth   mu [n_obj, n_combos, D], labels [n_obj], obj_ids [n_obj],
                     combo_views [n_obj, n_combos, 3] (disjoint view sets)

Defaults reproduce the v3 pretraining setup: latent_multiplier=80 (D=240),
mdm_multiplier=1.0, category=all.

Usage:
    python tools/export_mdm_latent.py \
        --dataroot /data/Dataset/MVP/raw \
        --checkpoint output/mdm_pretrain/<timestamp>/mdm_pretrained.pth
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from utils.config import load_config, merge_args_into_config
from datasets.data_utils import build_dataset
from datasets.shapenet import ShapeNetMVPDataset

ID2CAT = {v: k for k, v in ShapeNetMVPDataset.CAT2ID.items()}
CATEGORIES = [ID2CAT[i] for i in range(len(ID2CAT))]


def build_mdm(cfg, device, seed=None):
    from model.factory import build_latent_module
    if seed is not None:
        torch.manual_seed(seed)
    mdm = build_latent_module(cfg).to(device)
    mdm.eval()
    return mdm


@torch.no_grad()
def encode_mu(mdm, views, bs=64):
    """views: [N, k, sv, 3] tensor on device -> mu [N, D] (cpu)."""
    out = []
    for s in range(0, len(views), bs):
        v = views[s:s + bs]
        x = torch.cat([v[:, i].transpose(1, 2) for i in range(v.shape[1])],
                      dim=-1)  # [B, 3, k*sv]
        _, _, mu = mdm.encoder(x)
        out.append(mu.cpu())
    return torch.cat(out)


def object_views(dataset, obj_id, view_ids, svpoints):
    pcs = [dataset.random_sample(
        dataset.input_data[obj_id * dataset.max_views + i], svpoints)
        for i in view_ids]
    return np.stack(pcs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/mvp_chair_jmtp1_mdm.yaml')
    parser.add_argument('--dataroot', default='/data/Dataset/MVP/raw')
    parser.add_argument('--checkpoint',
                        default='output/mdm_pretrain/2026-09-09-14-25-38/'
                                'mdm_pretrained.pth')
    parser.add_argument('--latent_multiplier', type=int, default=80)
    parser.add_argument('--mdm_multiplier', type=float, default=1.0)
    parser.add_argument('--v2_per_cat', type=int, default=12,
                        help='objects per category for the combo export')
    parser.add_argument('--v2_combos', type=int, default=4,
                        help='disjoint 3-view combos per object')
    parser.add_argument('--bs', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='output/mdm_export')
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)
    cfg.data.category = 'all'
    cfg.mdm.latent_multiplier = args.latent_multiplier
    cfg.mdm.multiplier = args.mdm_multiplier
    cfg.mdm.vae.setdefault('recon_loss', {})['enabled'] = True
    cfg.mdm.vae['recon_points'] = 512

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    mdm = build_mdm(cfg, device)
    state = torch.load(args.checkpoint, map_location='cpu')
    mdm.load_state_dict(state['mdm_state'], strict=True)
    mdm.eval()
    mdm_random = build_mdm(cfg, device, seed=1234)  # same arch, random init
    latent_dim = cfg.mdm.views * cfg.mdm.latent_multiplier
    print(f'latent dim: {latent_dim} | checkpoint: {args.checkpoint}')

    ds = build_dataset(cfg, split='test')
    mv = ds.max_views
    n_objects = len(ds) // mv
    sv = cfg.data.svpoints
    obj_labels = np.array(ds.labels)[::mv][:n_objects]
    print(f'test objects: {n_objects}, views per object: {mv}, sv: {sv}')
    rng = np.random.RandomState(args.seed)

    # ---- V1: one 3-view encoding per object --------------------------------
    view_ids = np.stack([rng.choice(mv, 3, replace=False)
                         for _ in range(n_objects)])
    inputs = np.stack([object_views(ds, o, view_ids[o], sv)
                       for o in range(n_objects)])
    inputs = torch.from_numpy(inputs).float().to(device)
    mu_trained = encode_mu(mdm, inputs, args.bs)
    mu_random = encode_mu(mdm_random, inputs, args.bs)
    path = os.path.join(args.out, 'v1_mu_test.pth')
    torch.save({'mu_trained': mu_trained, 'mu_random': mu_random,
                'labels': torch.from_numpy(obj_labels),
                'views': torch.from_numpy(view_ids),
                'categories': CATEGORIES}, path)
    print(f'saved {path}  mu {tuple(mu_trained.shape)}')

    # ---- V2: several disjoint 3-view combos per object ----------------------
    per_cat, n_combos = args.v2_per_cat, args.v2_combos
    obj_ids = []
    for c in range(len(CATEGORIES)):
        ids = np.where(obj_labels == c)[0]
        obj_ids.append(rng.choice(ids, min(per_cat, len(ids)), replace=False))
    obj_ids = np.concatenate(obj_ids)
    combo_views = np.stack([
        rng.permutation(mv)[:n_combos * 3].reshape(n_combos, 3)
        for _ in range(len(obj_ids))])  # disjoint combos per object
    flat = np.stack([object_views(ds, o, combo_views[i].reshape(-1), sv)
                     for i, o in enumerate(obj_ids)])  # [n, k*3 views...]
    flat = torch.from_numpy(flat).float().to(device)
    flat = flat.reshape(len(obj_ids) * n_combos, 3, sv, 3)
    mu = encode_mu(mdm, flat, args.bs)
    mu = mu.reshape(len(obj_ids), n_combos, -1)
    path = os.path.join(args.out, 'v2_mu_combos.pth')
    torch.save({'mu': mu,
                'labels': torch.from_numpy(obj_labels[obj_ids]),
                'obj_ids': torch.from_numpy(obj_ids),
                'combo_views': torch.from_numpy(combo_views),
                'categories': CATEGORIES}, path)
    print(f'saved {path}  mu {tuple(mu.shape)}')


if __name__ == '__main__':
    main()
