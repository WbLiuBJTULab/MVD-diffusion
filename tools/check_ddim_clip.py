"""Quick DDIM sanity check: compare clip_denoised on/off for a few test samples.

Runs the sampler on the first N test samples with clip_denoised=False and
True and prints the generated region's abs-max per sample.

Usage (on the GPU server, from the project root):
    python tools/check_ddim_clip.py \
        --config configs/mvp_chair_full_ddim.yaml \
        --dataroot /data/Dataset/MVP/raw \
        --model output/mvp_chair_full/<timestamp>/latest.pth \
        --num_samples 16
"""
import argparse
import os
import sys

# Allow running as `python tools/check_ddim_clip.py` from the project root:
# script dir is tools/, so imports of project packages need the parent on path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from utils.config import load_config, merge_args_into_config
from utils.diffusion_utils import get_betas
from datasets.data_utils import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--dataroot')
    parser.add_argument('--model', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--num_samples', type=int, default=16)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)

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

    test_dataset = build_dataset(cfg, split='test')

    header = 'sample |  clip OFF |  clip ON   (generated-region abs max; healthy ~= <=1)'
    print(header)
    print('-' * len(header))
    # Test set is 150 objects x 26 consecutive views; take an evenly-spaced
    # subset of objects.
    n = min(args.num_samples, len(test_dataset))
    indices = [int(i) for i in torch.linspace(0, len(test_dataset) - 1, n)]
    with torch.no_grad():
        for i in indices:
            data = test_dataset[i]
            x = data['partial_point'][0].t().unsqueeze(0)  # [1, 3, svpoints]
            row = [i]
            for clip in (False, True):
                # Same init noise for ON/OFF within a sample, but a different
                # seed per sample so the check does not hinge on one lucky draw.
                torch.manual_seed(i)
                recon = model.sample([x], clip_denoised=clip).detach().cpu()
                row.append(recon.abs().max().item())
            print('{:6d} | {:9.2f} | {:9.2f}'.format(*row))


if __name__ == '__main__':
    main()
