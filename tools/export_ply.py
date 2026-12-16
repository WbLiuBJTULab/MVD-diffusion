"""Batch .ply export of GT / partial / reconstruction triplets for Blender+PCV rendering.

Two modes:

  saved  Export from a finished test run directory (no dataset needed):
         reads <run_dir>/config.yaml, syn/ours_results.pth and syn/recon_gt.pth.
         In constrained (JMTP) mode the partial cloud is recovered from the
         recon prefix (pc[:, :svpoints]); in generative mode it is skipped.

  infer  Load a checkpoint and run the model on selected test objects
         (requires the dataset). The partial cloud comes from the model input
         directly, so it is exact regardless of JMTP mode.

Output layout (per invocation):
    <outdir>/<category>_{gt,partial,recon}_<row>.ply
    <outdir>/manifest.json

Typical usage:
  # local, from a saved run:
  python tools/export_ply.py --mode saved \
      --run_dir output/test/<train_ts>/<test_ts> \
      --method ours --objects 13 --views 0

  # server, fresh inference:
  python tools/export_ply.py --mode infer \
      --config configs/mvp_chair_full_v3.yaml \
      --model output/mvp_chair_full_v3/<ts>/latest.pth \
      --dataroot /data/Dataset/MVP/raw --method ours --objects 13 --views 0
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import yaml

from utils.visualize import pcwrite

MAX_VIEWS_FALLBACK = {'mvp': 26, 'pcn': 8}
KINDS = ('gt', 'partial', 'recon')


def parse_int_list(text):
    return [int(t) for t in str(text).split(',') if t.strip() != '']


def resolve_max_views(cfg_data, n_rows=None):
    """Views per object: config value, else dataset-type default."""
    mv = cfg_data.get('max_views')
    if mv:
        return int(mv)
    return MAX_VIEWS_FALLBACK.get(str(cfg_data.get('dataset', 'mvp')).lower(), 26)


def select_rows(args, max_views, n_rows):
    """Turn --samples / --objects+--views / --num_objects into row indices."""
    if args.samples is not None:
        rows = parse_int_list(args.samples)
    else:
        if args.objects is not None:
            objects = parse_int_list(args.objects)
        else:
            n_objects = n_rows // max_views
            rng = np.random.RandomState(args.seed)
            objects = sorted(rng.choice(n_objects,
                                        min(args.num_objects, n_objects),
                                        replace=False).tolist())
        views = parse_int_list(args.views)
        rows = [o * max_views + v for o in objects for v in views]
    for r in rows:
        if not 0 <= r < n_rows:
            raise IndexError(f'row {r} out of range (n_rows={n_rows})')
    return rows


def write_triplet(outdir, category, row, clouds):
    """clouds: dict kind -> [N, 3] ndarray (missing kinds are skipped)."""
    entries = {}
    for kind, pc in clouds.items():
        if pc is None:
            continue
        pc = np.asarray(pc, dtype=np.float64)
        name = f'{category}_{kind}_{row:04d}.ply'
        pcwrite(os.path.join(outdir, name), pc)
        entries[kind] = {'file': name, 'npoints': int(pc.shape[0])}
    return entries


def write_manifest(outdir, info):
    path = os.path.join(outdir, 'manifest.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f'manifest -> {path}')


# ---------------------------------------------------------------------------
# mode: saved
# ---------------------------------------------------------------------------
def export_saved(args):
    run_dir = args.run_dir
    cfg_path = os.path.join(run_dir, 'config.yaml')
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    syn_dir = os.path.join(run_dir, 'syn')
    gt = torch.load(os.path.join(syn_dir, 'recon_gt.pth'), map_location='cpu')
    ours = torch.load(os.path.join(syn_dir, 'ours_results.pth'), map_location='cpu')
    recon = ours['pc']

    # Single-view protocol saves [B, V, N, 3] (V copies of the same cloud);
    # the multi-view-fill protocol saves [S, N, 3]. Keep one copy per sample.
    if gt.dim() == 4:
        gt = gt[:, 0]
    if recon.dim() == 4:
        recon = recon[:, 0]

    category = args.category or cfg['data'].get('category', 'all')
    svpoints = int(cfg['data'].get('svpoints', 0))
    constrained = bool(cfg.get('jmtp', {}).get('enabled', True)) \
        and bool(cfg.get('test', {}).get('partial_set', False))
    if not constrained:
        print('[saved] generative run (jmtp off / partial_set false): '
              'no partial prefix in recon, partial .ply skipped')

    max_views = resolve_max_views(cfg['data'])
    rows = select_rows(args, max_views, gt.shape[0])

    outdir = args.outdir or os.path.join(
        'output', 'ply_export', args.method, str(category))
    os.makedirs(outdir, exist_ok=True)

    manifest = {
        'mode': 'saved', 'run_dir': os.path.abspath(run_dir),
        'category': category, 'method': args.method,
        'max_views': max_views, 'constrained_prefix': constrained,
        'svpoints': svpoints, 'samples': {},
    }
    for row in rows:
        clouds = {
            'gt': gt[row].numpy(),
            'partial': recon[row, :svpoints].numpy() if constrained else None,
            'recon': recon[row].numpy(),
        }
        manifest['samples'][str(row)] = {
            'object': row // max_views, 'view': row % max_views,
            **write_triplet(outdir, category, row, clouds),
        }
        print(f'[saved] row {row} -> {outdir}')
    write_manifest(outdir, manifest)


# ---------------------------------------------------------------------------
# mode: infer
# ---------------------------------------------------------------------------
@torch.no_grad()
def export_infer(args):
    from utils.config import load_config, merge_args_into_config
    from utils.diffusion_utils import get_betas
    from datasets.data_utils import build_dataset
    from model.factory import build_diffusion_pipeline

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)

    betas = get_betas(
        cfg.diffusion.schedule_type,
        cfg.diffusion.beta_start,
        cfg.diffusion.beta_end,
        cfg.diffusion.time_num,
    )
    model = build_diffusion_pipeline(cfg, betas)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        model = model.cuda()
    model.multi_gpu_wrapper(torch.nn.parallel.DataParallel)
    model.eval()
    state = torch.load(cfg.test.model, map_location='cpu')
    model.load_state_dict(state['model_state'], strict=False)
    print(f'[infer] checkpoint: {cfg.test.model}')

    dataset = build_dataset(cfg, split='test')
    max_views = dataset.max_views
    n_rows = len(dataset)

    category = args.category or cfg.data.category
    rows = select_rows(args, max_views, n_rows)

    outdir = args.outdir or os.path.join(
        'output', 'ply_export', args.method, str(category))
    os.makedirs(outdir, exist_ok=True)

    jmtp_enabled = cfg.get('jmtp', {}).get('enabled', True)
    svpoints = cfg.data.svpoints
    clip = cfg.test.get('clip_denoised', False)

    manifest = {
        'mode': 'infer', 'config': os.path.abspath(args.config),
        'checkpoint': os.path.abspath(cfg.test.model),
        'category': category, 'method': args.method,
        'max_views': max_views, 'svpoints': svpoints, 'samples': {},
    }
    for row in rows:
        data = dataset[row]
        partial = data['partial_point'][0].float()          # [svpoints, 3]
        gt = data['complete_point'].float()                 # [npoints, 3]
        x = partial.transpose(0, 1).unsqueeze(0).to(device)  # [1, 3, svpoints]
        recon = model.sample([x], clip_denoised=clip).detach().cpu()
        if cfg.test.partial_set and jmtp_enabled:
            recon = torch.cat([x.cpu(), recon], dim=-1)      # [1, 3, total]
        recon = recon.transpose(1, 2)[0]                     # [total, 3]

        manifest['samples'][str(row)] = {
            'object': row // max_views, 'view': row % max_views,
            **write_triplet(outdir, category, row, {
                'gt': gt.numpy(),
                'partial': partial.numpy(),
                'recon': recon.numpy(),
            }),
        }
        print(f'[infer] row {row} -> {outdir}')
    write_manifest(outdir, manifest)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['saved', 'infer'], required=True)
    parser.add_argument('--method', default='ours',
                        help='method name, used as the output subdirectory')
    parser.add_argument('--outdir', help='default output/ply_export/<method>/<category>')
    parser.add_argument('--category', help='override category name for file naming')

    # saved mode
    parser.add_argument('--run_dir', help='test run dir with config.yaml + syn/')

    # infer mode (merged into cfg via merge_args_into_config)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--dataset', choices=['pcn', 'mvp'])
    parser.add_argument('--dataroot')
    parser.add_argument('--model', help='checkpoint path (infer mode)')
    parser.add_argument('--gpu', type=int, default=0)

    # sample selection
    parser.add_argument('--samples',
                        help='explicit dataset row indices, e.g. "0,13,338"')
    parser.add_argument('--objects',
                        help='object indices; row = object*max_views + view')
    parser.add_argument('--views', default='0',
                        help='view index per object, e.g. "0" or "0,8,16"')
    parser.add_argument('--num_objects', type=int, default=4,
                        help='random objects when neither --samples nor --objects')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    if args.mode == 'saved':
        if not args.run_dir:
            parser.error('--mode saved requires --run_dir')
        export_saved(args)
    else:
        if not args.model:
            parser.error('--mode infer requires --model')
        export_infer(args)


if __name__ == '__main__':
    main()
