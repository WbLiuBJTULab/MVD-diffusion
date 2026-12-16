"""Configuration loading utilities."""
import os
import yaml
import argparse

from utils.config_validator import fill_defaults, validate_config


def load_config(config_path='configs/default.yaml', validate=True):
    """Load YAML config file and fill/validate defaults.

    Args:
        config_path: path to YAML config.
        validate: whether to validate the config immediately.

    Returns:
        dict-like EasyDict for attribute-style access.
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg = EasyDict(cfg)
    cfg = fill_defaults(cfg)
    if validate:
        cfg = validate_config(cfg)
    return cfg


def merge_config(config_path=None, args=None):
    """Load YAML config and merge with argparse Namespace.

    Args:
        config_path: path to YAML config. If None, use default.
        args: argparse.Namespace or dict of command-line overrides.

    Returns:
        EasyDict with merged configuration.
    """
    if config_path is None:
        config_path = 'configs/default.yaml'
    cfg = load_config(config_path)

    if args is not None:
        if isinstance(args, argparse.Namespace):
            args = vars(args)
        # Flatten nested overrides are not supported here; only top-level keys.
        for key, val in args.items():
            if val is None:
                continue
            if key in cfg and isinstance(cfg[key], dict):
                # If value is a dict, update recursively (e.g. --dataset mvp -> data.dataset)
                if isinstance(val, dict):
                    cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg


def merge_args_into_config(cfg, args):
    """Merge command-line args into config, supporting nested mapping.

    Supported mappings:
        --dataset       -> data.dataset
        --dataroot      -> data.dataroot
        --category      -> data.category
        --bs            -> train.bs
        --niter         -> train.niter
        --lr            -> train.lr
        --model         -> test.model (or train.resume)
        --mode          -> test.mode
        --gpu           -> distributed.gpu
        --distributed   -> distributed.distribution_type
    """
    if isinstance(args, argparse.Namespace):
        args = vars(args)

    mapping = {
        'dataset': ('data', 'dataset'),
        'dataroot': ('data', 'dataroot'),
        'category': ('data', 'category'),
        'npoints': ('data', 'npoints'),
        'svpoints': ('data', 'svpoints'),
        'num_views': ('data', 'num_views'),
        'bs': ('train', 'bs'),
        'niter': ('train', 'niter'),
        'lr': ('train', 'lr'),
        'beta1': ('train', 'beta1'),
        'decay': ('train', 'decay'),
        'grad_clip': ('train', 'grad_clip'),
        'lr_gamma': ('train', 'lr_gamma'),
        'manualSeed': ('train', 'manualSeed'),
        'model': ('test', 'model'),
        'mode': ('test', 'mode'),
        'eval_path': ('test', 'eval_path'),
        'save_interval': ('test', 'save_interval'),
        'exp_name': ('logging', 'exp_name'),
        'gpu': ('distributed', 'gpu'),
        'distributed': ('distributed', 'distribution_type'),
        'world_size': ('distributed', 'world_size'),
        'dist_url': ('distributed', 'dist_url'),
        'rank': ('distributed', 'rank'),
    }

    for key, val in args.items():
        if val is None:
            continue
        if key in mapping:
            section, subkey = mapping[key]
            if section not in cfg:
                cfg[section] = {}
            cfg[section][subkey] = val
        elif key in cfg:
            cfg[key] = val
        # else ignore unknown keys

    cfg = validate_config(cfg)
    return cfg


class EasyDict(dict):
    """Convenience dict that allows attribute access."""
    def __init__(self, d=None):
        if d is not None:
            for k, v in d.items():
                if isinstance(v, dict):
                    self[k] = EasyDict(v)
                else:
                    self[k] = v

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __setitem__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, EasyDict):
            value = EasyDict(value)
        super().__setitem__(key, value)
