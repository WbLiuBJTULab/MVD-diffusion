"""Training entry point for MVD-diffusion.

All training logic lives in `engine.trainer`. This script only parses arguments,
loads configuration, and launches the training engine.
"""
import os
import argparse

import torch
import torch.multiprocessing as mp

from utils.config import load_config, merge_args_into_config
from utils.experiment_utils import get_output_dir, copy_source, save_config
from datasets.data_utils import build_dataset
from engine.trainer import run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--dataset', choices=['pcn', 'mvp'])
    parser.add_argument('--dataroot')
    parser.add_argument('--category')
    parser.add_argument('--bs', type=int)
    parser.add_argument('--niter', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--model', default='', help='path to checkpoint to resume training')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--distributed', choices=['multi', 'single', 'null'])
    parser.add_argument('--world_size', type=int)
    parser.add_argument('--dist_url')
    parser.add_argument('--rank', type=int)
    parser.add_argument('--exp_name')
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)

    if cfg.distributed.distribution_type == 'null':
        cfg.distributed.distribution_type = None

    exp_name = cfg.get('exp_name') or cfg.logging.get('exp_name', 'train')
    output_dir = get_output_dir('.', exp_name, cfg.logging.output_base)
    os.makedirs(output_dir, exist_ok=True)
    copy_source(__file__, output_dir)
    save_config(cfg, output_dir)

    train_dataset = build_dataset(cfg, split='train')
        # JMTP off: denoising target is the full cloud, so noise covers npoints.
    noise_length = (cfg.data.npoints - cfg.data.svpoints
                    if cfg.get('jmtp', {}).get('enabled', True)
                    else cfg.data.npoints)
    noises_init = torch.randn(
        len(train_dataset),
        noise_length,
        cfg.model.nc,
    )

    if cfg.distributed.dist_url == 'env://' and cfg.distributed.world_size == -1:
        cfg.distributed.world_size = int(os.environ['WORLD_SIZE'])

    if cfg.distributed.distribution_type == 'multi':
        ngpus_per_node = torch.cuda.device_count()
        cfg.distributed.world_size = ngpus_per_node * cfg.distributed.world_size
        mp.spawn(
            run_training,
            nprocs=ngpus_per_node,
            args=(cfg, output_dir, train_dataset, noises_init),
        )
    else:
        gpu = cfg.distributed.gpu
        run_training(gpu, cfg, output_dir, train_dataset, noises_init)


if __name__ == '__main__':
    main()
