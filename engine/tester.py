"""Testing / visualization engine for MVD-diffusion."""
import os
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from datasets.data_utils import build_dataset, build_dataloader


def evaluate_reconstruction(cfg, model, save_dir, logger):
    """Run reconstruction evaluation on the test set."""
    num_views = cfg.data.num_views
    mdm_views = cfg.mdm.views if cfg.mdm.enabled else 0

    test_dataset = build_dataset(cfg, split='test')
    test_dataloader, _ = build_dataloader(test_dataset, cfg, split='test')

    ref = []
    samples = []

    for i, data in tqdm(enumerate(test_dataloader), total=len(test_dataloader), desc='Reconstructing Samples'):
        x_all = data['partial_point']
        gt_all = data['complete_point']

        B, V, N, C = x_all.shape

        gt = gt_all.transpose(1, 2).contiguous()
        gt_all = gt_all[:, None, :, :].expand(-1, V, -1, -1)
        x = x_all.reshape(B * V, N, C).transpose(1, 2).contiguous()

        if cfg.test.mode == 'visualize':
            # Test datasets return one view per object; pass the list form.
            recon = model.sample(
                [x[:, :, :cfg.data.svpoints]],
                clip_denoised=cfg.test.get('clip_denoised', False),
                save_dir=os.path.join(save_dir, f'sample_{i:04d}'),
                save_interval=cfg.test.save_interval,
            ).detach().cpu()
        else:
            recon = model.sample(
                [x[:, :, :cfg.data.svpoints]],
                clip_denoised=cfg.test.get('clip_denoised', False),
            ).detach().cpu()

        # Generative mode (JMTP off) returns the full cloud; GT stays whole.
        jmtp_enabled = cfg.get('jmtp', {}).get('enabled', True)
        if cfg.test.partial_set and jmtp_enabled:
            # x is [B*V, 3, svpoints], recon is [B, 3, noise_length]; take the
            # first view of each sample as the partial prefix.
            partial_prefix = x[:, :, :cfg.data.svpoints].reshape(
                B, V, 3, cfg.data.svpoints
            )[:, 0, :, :].contiguous()
            recon = torch.cat([partial_prefix, recon], dim=-1)
        elif not cfg.test.partial_set:
            gt_all = gt_all[:, :, cfg.data.svpoints:, :]

        recon = recon.transpose(1, 2).contiguous()
        recon_adj = recon[:, None, :, :].expand(-1, V, -1, -1)

        ref.append(gt_all)
        samples.append(recon_adj)

    ref_pcs = torch.cat(ref, dim=0)
    sample_pcs = torch.cat(samples, dim=0)

    B, V, N, C = ref_pcs.shape

    torch.save(ref_pcs.reshape(B, V, N, C), os.path.join(save_dir, 'recon_gt.pth'))

    from metrics.evaluation_metrics import EMD_CD
    results = EMD_CD(
        sample_pcs.reshape(B * V, N, C),
        ref_pcs.reshape(B * V, N, C),
        cfg.test.metrics_bs,
        reduced=False,
    )
    results = {
        ky: val.reshape(B, V) if val.shape == torch.Size([B * V]) else val
        for ky, val in results.items()
    }

    pprint({key: val.mean().item() for key, val in results.items()})
    logger.info({key: val.mean().item() for key, val in results.items()})

    # Persist a plain-text metrics summary next to the experiment dir.
    results_path = os.path.normpath(os.path.join(save_dir, '..', 'results.txt'))
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write('checkpoint: %s\n' % cfg.test.model)
        for key, val in results.items():
            f.write('%s: %.6f\n' % (key, val.mean().item()))
    logger.info('Metrics summary written to %s' % results_path)

    results['pc'] = sample_pcs
    torch.save(results, os.path.join(save_dir, 'ours_results.pth'))

    del ref_pcs, results


def evaluate_reconstruction_mv(cfg, model, save_dir, logger):
    """Multi-view-input evaluation: anchor view + deterministic fill views.

    Every test item keeps its own view as the anchor (slot 0); the remaining
    K-1 condition slots are filled with views (anchor + j*step) mod max_views.
    Enabled via cfg.test.num_input_views > 1.
    """
    import math

    K = int(cfg.test.get('num_input_views', 1))
    assert K > 1, 'use evaluate_reconstruction for the single-view protocol'
    jmtp_enabled = cfg.get('jmtp', {}).get('enabled', True)

    test_dataset = build_dataset(cfg, split='test')
    max_views = test_dataset.max_views
    n_samples = len(test_dataset)
    step = max_views // K  # aux view j: (anchor + j*step) % max_views

    ref = []
    samples = []
    bs = cfg.test.bs
    n_batches = math.ceil(n_samples / bs)
    for bi in tqdm(range(n_batches), desc=f'Reconstructing Samples ({K}-view fill)'):
        idxs = range(bi * bs, min((bi + 1) * bs, n_samples))
        views_list = []   # K tensors [B, 3, svpoints]; slot 0 = anchor
        gts = []
        for k in range(K):
            views_k, gts_k = [], []
            for i in idxs:
                o, v = i // max_views, i % max_views
                vi = v if k == 0 else (v + k * step) % max_views
                data = test_dataset[o * max_views + vi]
                views_k.append(data['partial_point'][0])          # [svpoints, 3]
                gts_k.append(data['complete_point'])              # [npoints, 3]
            views_list.append(
                torch.stack(views_k).transpose(1, 2).contiguous())
            gts.append(torch.stack(gts_k))
        gt = gts[0].transpose(1, 2).contiguous()                  # [B, 3, npoints]

        recon = model.sample(
            views_list,
            clip_denoised=cfg.test.get('clip_denoised', False),
        ).detach().cpu()

        if cfg.test.partial_set and jmtp_enabled:
            # Constrained mode: output = anchor view ∪ predicted part.
            recon = torch.cat([views_list[0], recon], dim=-1)

        ref.append(gt)
        samples.append(recon)

    ref_pcs = torch.cat(ref, dim=0).transpose(1, 2).contiguous()      # [N, npoints, 3]
    sample_pcs = torch.cat(samples, dim=0).transpose(1, 2).contiguous()

    torch.save(ref_pcs, os.path.join(save_dir, 'recon_gt.pth'))

    from metrics.evaluation_metrics import EMD_CD
    results = EMD_CD(sample_pcs, ref_pcs, cfg.test.metrics_bs, reduced=False)

    pprint({key: val.mean().item() for key, val in results.items()})
    logger.info({
        'protocol': 'multi_view_fill K=%d (anchor + stride-%d fill), %d samples'
                    % (K, step, len(sample_pcs)),
        **{key: val.mean().item() for key, val in results.items()},
    })

    results_path = os.path.normpath(os.path.join(save_dir, '..', 'results.txt'))
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write('checkpoint: %s\n' % cfg.test.model)
        f.write('protocol: multi_view_fill K=%d step=%d n_samples=%d\n'
                % (K, step, len(sample_pcs)))
        for key, val in results.items():
            f.write('%s: %.6f\n' % (key, val.mean().item()))
    logger.info('Metrics summary written to %s' % results_path)

    results['pc'] = sample_pcs
    torch.save(results, os.path.join(save_dir, 'ours_results.pth'))

    del ref_pcs, results


def evaluate_saved_results(cfg, saved_dir):
    """Evaluate metrics from saved results."""
    from metrics.evaluation_metrics import compute_all_metrics

    gt_pth = os.path.join(saved_dir, 'recon_gt.pth')
    ours_pth = os.path.join(saved_dir, 'ours_results.pth')
    gt = torch.load(gt_pth).permute(1, 0, 2, 3)
    ours = torch.load(ours_pth)['pc'].permute(1, 0, 2, 3)

    all_res = {}
    for i, (gt_, ours_) in enumerate(zip(gt, ours)):
        results = compute_all_metrics(gt_, ours_, cfg.test.metrics_bs)
        for key, val in results.items():
            if i == 0:
                all_res[key] = val
            else:
                all_res[key] += val
        pprint(results)

    for key, val in all_res.items():
        all_res[key] = val / gt.shape[0]

    pprint({key: val.mean().item() for key, val in all_res.items()})
