"""Testing / visualization entry point for MVD-diffusion."""
import os
import re
import argparse

import torch
import torch.nn as nn

from utils.config import load_config, merge_args_into_config
from utils.diffusion_utils import get_betas
from utils.experiment_utils import (
    set_seed, setup_logging, get_output_dir, copy_source, setup_output_subdirs,
    save_config,
)
from engine.tester import (
    evaluate_reconstruction, evaluate_reconstruction_mv, evaluate_saved_results,
)


def _train_run_id(model_path):
    """Extract the training-run timestamp from a checkpoint path such as
    output/mvp_chair_full/2026-08-27-15-29-49/latest.pth. None if not found."""
    matches = re.findall(r'\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}', model_path or '')
    return matches[-1] if matches else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--dataset', choices=['pcn', 'mvp'])
    parser.add_argument('--dataroot')
    parser.add_argument('--category')
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=['test', 'visualize'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--eval_path', default='')
    parser.add_argument('--save_interval', type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args_into_config(cfg, args)

    if cfg.test.mode == 'visualize':
        set_seed(cfg.train)

    if cfg.test.eval_path == '':
        # Group test outputs under the training run's timestamp:
        # output/test/<train_timestamp>/<test_timestamp>/
        train_id = _train_run_id(cfg.test.model)
        exp_id = os.path.join(cfg.test.mode, train_id) if train_id else cfg.test.mode
        output_dir = get_output_dir('.', exp_id, cfg.logging.output_base)
        print('output_dir:', output_dir)
    else:
        output_dir = cfg.test.eval_path
        print('output_dir (set):', output_dir)

    os.makedirs(output_dir, exist_ok=True)
    copy_source(__file__, output_dir)
    save_config(cfg, output_dir)
    logger = setup_logging(output_dir)

    outf_syn, = setup_output_subdirs(output_dir, 'syn')

    # Delay import to avoid loading CUDA extensions when only parsing args.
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

    with torch.no_grad():
        logger.info("Resume Path:%s" % cfg.test.model)
        resumed_param = torch.load(cfg.test.model)
        model.load_state_dict(resumed_param['model_state'], strict=False)

        if cfg.test.eval_recon_mvr:
            if int(cfg.test.get('num_input_views', 1)) > 1:
                # Multi-view protocol: K distinct views per object, one
                # completion per object.
                evaluate_reconstruction_mv(cfg, model, outf_syn, logger)
            else:
                evaluate_reconstruction(cfg, model, outf_syn, logger)

        if cfg.test.eval_saved:
            evaluate_saved_results(cfg, outf_syn)


if __name__ == '__main__':
    main()
