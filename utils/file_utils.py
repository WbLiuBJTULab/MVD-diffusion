"""Compatibility re-exports that delegate to utils.experiment_utils."""
import logging

from utils.experiment_utils import (
    set_global_gpu_env as _set_global_gpu_env,
    copy_source as _copy_source,
    setup_logging as _setup_logging,
    get_output_dir as _get_output_dir,
    setup_output_subdirs as _setup_output_subdirs,
    set_seed as _set_seed,
)

logger = logging.getLogger()


def set_global_gpu_env(opt):
    return _set_global_gpu_env(opt)


def copy_source(file, output_dir):
    return _copy_source(file, output_dir)


def setup_logging(output_dir):
    return _setup_logging(output_dir)


def get_output_dir(prefix, exp_id):
    return _get_output_dir(prefix, exp_id)


def setup_output_subdirs(output_dir, *subfolders):
    return _setup_output_subdirs(output_dir, *subfolders)


def set_seed(opt):
    return _set_seed(opt)
