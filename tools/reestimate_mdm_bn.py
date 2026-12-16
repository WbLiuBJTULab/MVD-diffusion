"""Post-hoc BatchNorm re-estimation for the MDM module ("precise BN").

Reloads a checkpoint, resets only the MDM's BN running stats, and re-collects
them by forwarding real training batches through the MDM in train mode (no
gradients, no weight updates). The rest of the model is untouched. Output is a
patched checkpoint saved next to the input one.

Usage (on the GPU server, from the project root):
    python tools/reestimate_mdm_bn.py \
        --config configs/mvp_chair_full.yaml \
        --dataroot /data/Dataset/MVP/raw \
        --model output/mvp_chair_full/<timestamp>/latest.pth \
        --num_batches 200
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.config import load_config, merge_args_into_config
from utils.diffusion_utils import get_betas
from datasets.data_utils import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--dataroot')
    parser.add_argument('--model', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--num_batches', type=int, default=200)
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)
    if not cfg.mdm.enabled:
        print('MDM disabled in this config; nothing to re-estimate.')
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
    resumed_param = torch.load(args.model)
    model.load_state_dict(resumed_param['model_state'], strict=False)

    mdm = model.mdm_module.module  # unwrap DataParallel for direct access

    # Reset running stats of every BN inside the MDM; momentum=None makes the
    # running stats an exact cumulative average over the batches we forward.
    bns = [m for m in mdm.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    print(f'reset {len(bns)} BN layers inside MDM')

    # Disable dropout while collecting so BN stats match eval-mode activations.
    dropouts = [m for m in mdm.modules() if isinstance(m, nn.Dropout)]
    for d in dropouts:
        d.p = 0.0

    train_dataset = build_dataset(cfg, split='train')
    loader = DataLoader(
        train_dataset, batch_size=cfg.train.bs, shuffle=True,
        num_workers=4, drop_last=True,
    )

    device = next(mdm.parameters()).device
    mdm.train()  # BN collects stats; dropout is disabled above so the
                 # collected stats match eval-mode activations exactly.
    n_done = 0
    with torch.no_grad():
        for data in loader:
            if n_done >= args.num_batches:
                break
            # MDM training input: the leading svpoints region of each packed
            # MDM slot (mirrors pipeline.train_step), concatenated per slot.
            slots = data['partial_point']  # [B, num_slots, svpoints, 3] or list
            if isinstance(slots, torch.Tensor):
                # take the first mdm.views slots' partial region
                views = [slots[:, j] for j in range(cfg.mdm.views)]
            else:
                views = slots[:cfg.mdm.views]
            mdm_input = torch.cat(
                [v.reshape(v.shape[0], -1, 3).transpose(1, 2) for v in views],
                dim=-1,
            ).to(device)
            mdm(mdm_input)
            n_done += 1
    mdm.eval()
    print(f're-estimated BN stats over {n_done} batches x bs={cfg.train.bs}')

    # Sanity: second hidden layer must be alive for a real input now.
    test_dataset = build_dataset(cfg, split='test')
    x = test_dataset[0]['partial_point'][0].t().unsqueeze(0).to(device)
    x = torch.cat([x] * cfg.mdm.views, dim=-1)
    with torch.no_grad():
        feats, _, _ = mdm.encoder.feat(x)
        h1 = torch.relu(mdm.encoder.bn1(mdm.encoder.fc1(feats)))
        pre2 = mdm.encoder.bn2(mdm.encoder.fc2(h1))
        mu = mdm.encoder.fc3(torch.relu(pre2))
    frac_pos = (pre2 > 0).float().mean().item()
    print(f'sanity (real test view): frac_pos={frac_pos:.2f} |mu|={mu.abs().mean().item():.4f}')
    if frac_pos == 0.0:
        print('WARNING: encoder still dead after re-estimation; do not use the patched checkpoint.')
        return

    out_path = args.out or args.model.replace('.pth', '_bnfixed.pth')
    # state lives in the DataParallel-wrapped model; dump it back in
    resumed_param['model_state'] = model.state_dict()
    torch.save(resumed_param, out_path)
    print(f'patched checkpoint written to {out_path}')


if __name__ == '__main__':
    main()
