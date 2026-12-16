"""MDM eval-mode health probe: does the encoder carry content at inference?

Loads a trained checkpoint and feeds real test views through the MDM module in
eval mode, reporting encoder pre-activation health (frac_pos), |mu|, logvar, and
whether the decoder output differs across objects beyond VAE sampling noise.

Usage (on the GPU server, from the project root):
    python tools/check_mdm_probe.py \
        --config configs/mvp_chair_full.yaml \
        --dataroot /data/Dataset/MVP/raw \
        --model output/mvp_chair_full/<timestamp>/latest.pth
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from utils.config import load_config, merge_args_into_config
from utils.diffusion_utils import get_betas
from datasets.data_utils import build_dataset


def encoder_internals(mdm, x):
    """Run the MDM encoder layer by layer (eval mode) and return internals."""
    feats, _, _ = mdm.encoder.feat(x)
    h1 = torch.relu(mdm.encoder.bn1(mdm.encoder.fc1(feats)))
    pre2 = mdm.encoder.bn2(mdm.encoder.fc2(h1))
    h2 = torch.relu(pre2)
    mu = mdm.encoder.fc3(h2)
    logvar = torch.clamp(mdm.encoder.fc4(h2), -30., 10.)
    return feats, h1, pre2, h2, mu, logvar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--dataroot')
    parser.add_argument('--model', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)
    if not cfg.mdm.enabled:
        print('MDM disabled in this config; nothing to probe.')
        return

    from model.factory import build_diffusion_pipeline

    betas = get_betas(
        cfg.diffusion.schedule_type,
        cfg.diffusion.beta_start,
        cfg.diffusion.beta_end,
        cfg.diffusion.time_num,
    )
    model = build_diffusion_pipeline(cfg, betas)
    if torch.cuda.is_available():
        model = model.cuda()

    def _transform_(m):
        return nn.parallel.DataParallel(m)

    model.multi_gpu_wrapper(_transform_)
    model.eval()
    resumed_param = torch.load(args.model)
    model.load_state_dict(resumed_param['model_state'], strict=False)
    # Unwrap DataParallel to access encoder internals.
    mdm = model.mdm_module.module
    device = next(mdm.parameters()).device

    test_dataset = build_dataset(cfg, split='test')
    # Two samples from different objects (test set: 150 objects x 26 views).
    views = []
    for idx in (0, 2600):
        data = test_dataset[idx]
        views.append(data['partial_point'][0].t().unsqueeze(0).to(device))  # [1,3,sv]

    def report(tag, x):
        with torch.no_grad():
            feats, h1, pre2, h2, mu, logvar = encoder_internals(mdm, x)
            dec_mu = mdm.decoder(mu)
            torch.manual_seed(0)
            z1 = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            torch.manual_seed(1)
            z2 = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            d_eps = (mdm.decoder(z1) - mdm.decoder(z2)).abs().mean()
        frac_pos = (pre2 > 0).float().mean().item()
        print(f"{tag:16s} frac_pos={frac_pos:5.2f} |h1|={h1.abs().mean():8.2f} "
              f"|mu|={mu.abs().mean():8.4f} logvar={logvar.mean():+6.2f} "
              f"|dec(mu)|={dec_mu.abs().mean():6.2f} eps-path diff={d_eps:5.2f}")
        return mu, dec_mu

    print(f"checkpoint: {args.model}")
    print(f"mdm views per slot concat: {cfg.mdm.views} x {cfg.data.svpoints} points")

    # --- train-mode probe: batch statistics, dropout off ---
    batch_views = []
    for idx in range(0, 2600, 260):  # 10 samples across different objects
        data = test_dataset[idx]
        batch_views.append(data['partial_point'][0].t().unsqueeze(0).to(device))
    xb = torch.cat([torch.cat([v] * cfg.mdm.views, dim=-1) for v in batch_views], dim=0)
    dropouts = [m for m in mdm.modules() if isinstance(m, nn.Dropout)]
    saved_p = [d.p for d in dropouts]
    for d in dropouts:
        d.p = 0.0
    mdm.train()
    with torch.no_grad():
        _, _, pre2_t, _, mu_t, _ = encoder_internals(mdm, xb)
    mdm.eval()
    for d, p in zip(dropouts, saved_p):
        d.p = p
    # content sensitivity: split the batch in half, compare mu across objects
    half = mu_t.shape[0] // 2
    mu_diff_train = (mu_t[:half] - mu_t[half:2 * half]).abs().mean().item()
    print(f"[train-mode BN] frac_pos={(pre2_t > 0).float().mean().item():5.2f} "
          f"|mu|={mu_t.abs().mean().item():.4f} "
          f"|mu diff across objects|={mu_diff_train:.4f}")
    print("(train-mode |mu| ~ 0 too => posterior collapse: the KL term won and "
          "the encoder never carried content; BN fixes cannot revive it)")
    print('-' * 78)

    # MDM input at inference is the concatenation of cfg.mdm.views views.
    x_a = torch.cat([views[0]] * cfg.mdm.views, dim=-1)
    x_b = torch.cat([views[1]] * cfg.mdm.views, dim=-1)
    x_n = torch.randn_like(x_a)

    mu_a, dec_a = report('real view A', x_a)
    mu_b, dec_b = report('real view B', x_b)
    report('pure noise', x_n)

    print('-' * 78)
    print(f"content path: |muA - muB| = {(mu_a - mu_b).abs().mean().item():.4f}, "
          f"|dec(muA) - dec(muB)| = {(dec_a - dec_b).abs().mean().item():.4f}")
    print("(if both ~0 while eps-path diff is large: the MDM carries no content "
          "at inference, only sampling noise)")


if __name__ == '__main__':
    main()
