"""Experiment setup utilities (logging, output dirs, random seeds)."""
import os
import random
import sys
import datetime
import shutil
import logging

import torch
import numpy as np


def set_global_gpu_env(opt):
    """Set CUDA_VISIBLE_DEVICES and default cuda device.

    Note: this assumes the user has NOT already set CUDA_VISIBLE_DEVICES.
    If opt.gpu is an integer index, it will be exposed as the only visible device.
    """
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(opt.gpu)
    if torch.cuda.is_available():
        torch.cuda.set_device(opt.gpu)


def copy_source(file, output_dir):
    """Copy a source file into the output directory for reproducibility."""
    os.makedirs(output_dir, exist_ok=True)
    shutil.copy2(file, os.path.join(output_dir, os.path.basename(file)))


def save_config(cfg, output_dir, filename='config.yaml'):
    """Dump the fully-resolved config (after CLI merge) into the output dir."""
    import yaml

    def _to_plain(obj):
        if isinstance(obj, dict):
            return {k: _to_plain(v) for k, v in obj.items()}
        return obj

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, filename), 'w', encoding='utf-8') as f:
        yaml.safe_dump(_to_plain(cfg), f, default_flow_style=False, sort_keys=False)


def setup_logging(output_dir, level=logging.INFO):
    """Setup file + console logging without duplicate handlers.

    Args:
        output_dir: directory where output.log will be written.
        level: logging level.

    Returns:
        logging.Logger configured with file and stdout handlers.
    """
    log_format = logging.Formatter("%(asctime)s : %(message)s")
    logger = logging.getLogger()
    # Remove existing handlers to avoid duplicates on repeated calls.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    output_file = os.path.join(output_dir, 'output.log')
    os.makedirs(output_dir, exist_ok=True)
    file_handler = logging.FileHandler(output_file)
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)

    logger.setLevel(level)
    return logger


def get_output_dir(prefix, exp_id, base='output'):
    """Create a timestamped output directory.

    Args:
        prefix: parent directory (usually project root).
        exp_id: experiment identifier (e.g. script name).
        base: base output folder name.

    Returns:
        Absolute path to the created output directory.
    """
    t = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    output_dir = os.path.join(prefix, base, exp_id, t)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def setup_output_subdirs(output_dir, *subfolders):
    """Create subfolders under output_dir and return their paths."""
    os.makedirs(output_dir, exist_ok=True)
    subfolder_list = []
    for sf in subfolders:
        curr_subf = os.path.join(output_dir, sf)
        os.makedirs(curr_subf, exist_ok=True)
        subfolder_list.append(curr_subf)
    return subfolder_list


def set_seed(opt):
    """Set random seeds for reproducibility.

    Reads opt.manualSeed. If None, assigns a random seed and prints it.
    """
    if getattr(opt, 'manualSeed', None) is None:
        opt.manualSeed = random.randint(1, 10000)
    print("Random Seed: ", opt.manualSeed)
    random.seed(opt.manualSeed)
    torch.manual_seed(opt.manualSeed)
    np.random.seed(opt.manualSeed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.manualSeed)
    # deterministic preferred for reproducibility; benchmark can be enabled for speed.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
