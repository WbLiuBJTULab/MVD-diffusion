"""Configuration validation and defaults for MVD-diffusion."""


class ConfigError(ValueError):
    """Raised when the configuration is invalid."""
    pass


def _get_section(cfg, section_path):
    """Traverse dotted section paths (e.g. 'model.backbone') and return dict."""
    parts = section_path.split('.')
    node = cfg
    for part in parts:
        if part not in node:
            raise ConfigError(f"Missing required config section: '{section_path}'")
        node = node[part]
    if not isinstance(node, dict):
        raise ConfigError(f"Config section '{section_path}' must be a dict")
    return node


def _require(cfg, section, key, expected_type=None, choices=None, min_val=None, max_val=None):
    full_key = f"{section}.{key}"
    section_node = _get_section(cfg, section)
    if key not in section_node:
        raise ConfigError(f"Missing required config key: '{full_key}'")

    value = section_node[key]
    if expected_type is not None and not isinstance(value, expected_type):
        raise ConfigError(
            f"Config key '{full_key}' must be of type {expected_type.__name__}, "
            f"got {type(value).__name__}"
        )

    if choices is not None and value not in choices:
        raise ConfigError(
            f"Config key '{full_key}' must be one of {choices}, got {value}"
        )

    if min_val is not None and value < min_val:
        raise ConfigError(
            f"Config key '{full_key}' must be >= {min_val}, got {value}"
        )
    if max_val is not None and value > max_val:
        raise ConfigError(
            f"Config key '{full_key}' must be <= {max_val}, got {value}"
        )

    return value


def fill_defaults(cfg):
    """Fill missing optional config values with sensible defaults."""
    if 'data' not in cfg:
        cfg.data = {}
    cfg.data.setdefault('dataset', 'mvp')
    cfg.data.setdefault('dataroot', 'data/ShapeNet')
    cfg.data.setdefault('category', 'chair')
    cfg.data.setdefault('npoints', 2048)
    cfg.data.setdefault('svpoints', 200)
    cfg.data.setdefault('num_views', 3)
    cfg.data.setdefault('max_views', None)
    cfg.data.setdefault('workers', 16)

    if 'mdm' not in cfg:
        cfg.mdm = {}
    cfg.mdm.setdefault('enabled', True)
    cfg.mdm.setdefault('views', 3)
    cfg.mdm.setdefault('multiplier', 0.25)
    cfg.mdm.setdefault('latent_multiplier', 20)
    cfg.mdm.setdefault('latent_module', 'vae')
    if 'vae' not in cfg.mdm:
        cfg.mdm.vae = {}
    cfg.mdm.vae.setdefault('output_channels', 64)
    cfg.mdm.vae.setdefault('encoder_dropout', 0.3)
    cfg.mdm.vae.setdefault('decoder_dropout', 0.3)
    cfg.mdm.vae.setdefault('encoder_feature_transform', False)
    cfg.mdm.vae.setdefault('use_kl_loss', False)
    cfg.mdm.vae.setdefault('kl_weight', 0.001)

    if 'jmtp' not in cfg:
        cfg.jmtp = {}
    cfg.jmtp.setdefault('enabled', True)

    if 'model' not in cfg:
        cfg.model = {}
    cfg.model.setdefault('nc', 3)
    cfg.model.setdefault('attention', True)
    cfg.model.setdefault('dropout', 0.1)
    cfg.model.setdefault('embed_dim', 64)
    if 'backbone' not in cfg.model:
        cfg.model.backbone = {}
    cfg.model.backbone.setdefault('name', 'pvcnn2')
    cfg.model.backbone.setdefault('width_multiplier', 1)
    cfg.model.backbone.setdefault('voxel_resolution_multiplier', 1)
    if 'sa_blocks' not in cfg.model.backbone:
        cfg.model.backbone.setdefault('sa_blocks', None)
    if 'fp_blocks' not in cfg.model.backbone:
        cfg.model.backbone.setdefault('fp_blocks', None)

    if 'diffusion' not in cfg:
        cfg.diffusion = {}
    cfg.diffusion.setdefault('beta_start', 0.0001)
    cfg.diffusion.setdefault('beta_end', 0.02)
    cfg.diffusion.setdefault('schedule_type', 'linear')
    cfg.diffusion.setdefault('time_num', 1000)
    cfg.diffusion.setdefault('loss_type', 'mse')
    cfg.diffusion.setdefault('model_mean_type', 'eps')
    cfg.diffusion.setdefault('model_var_type', 'fixedsmall')
    cfg.diffusion.setdefault('sampler', 'ddpm')
    cfg.diffusion.setdefault('ddim_steps', 100)
    cfg.diffusion.setdefault('ddim_eta', 0.0)

    if 'train' not in cfg:
        cfg.train = {}
    cfg.train.setdefault('bs', 50)
    cfg.train.setdefault('niter', 3200)
    cfg.train.setdefault('lr', 2e-4)
    cfg.train.setdefault('beta1', 0.5)
    cfg.train.setdefault('decay', 0.0)
    cfg.train.setdefault('grad_clip', None)
    cfg.train.setdefault('lr_gamma', 0.998)
    cfg.train.setdefault('saveIter', 200)
    cfg.train.setdefault('diagIter', 200)
    cfg.train.setdefault('vizIter', 200)
    cfg.train.setdefault('print_freq', 200)
    cfg.train.setdefault('manualSeed', 42)
    if 'completion_loss' not in cfg.train:
        cfg.train.completion_loss = {}
    cfg.train.completion_loss.setdefault('enabled', False)
    cfg.train.completion_loss.setdefault('type', 'cd')
    cfg.train.completion_loss.setdefault('weight', 1.0)
    cfg.train.completion_loss.setdefault('union', True)

    if 'test' not in cfg:
        cfg.test = {}
    cfg.test.setdefault('bs', 1)
    cfg.test.setdefault('metrics_bs', 8)
    cfg.test.setdefault('partial_set', True)
    cfg.test.setdefault('eval_recon_mvr', True)
    cfg.test.setdefault('eval_saved', False)
    cfg.test.setdefault('mode', 'test')
    cfg.test.setdefault('save_interval', 100)
    cfg.test.setdefault('model', '')
    cfg.test.setdefault('eval_path', '')
    cfg.test.setdefault('sep', True)

    if 'distributed' not in cfg:
        cfg.distributed = {}
    cfg.distributed.setdefault('distribution_type', 'single')
    cfg.distributed.setdefault('world_size', 1)
    cfg.distributed.setdefault('dist_url', 'tcp://127.0.0.1:9991')
    cfg.distributed.setdefault('dist_backend', 'nccl')
    cfg.distributed.setdefault('rank', 0)
    cfg.distributed.setdefault('gpu', None)

    if 'logging' not in cfg:
        cfg.logging = {}
    cfg.logging.setdefault('output_base', 'output')
    cfg.logging.setdefault('exp_name', None)
    cfg.logging.setdefault('tensorboard', True)
    cfg.logging.setdefault('csv', True)

    return cfg


def validate_config(cfg):
    """Validate the configuration and raise ConfigError on invalid values."""
    # Data section
    dataset = _require(cfg, 'data', 'dataset', expected_type=str, choices=['pcn', 'mvp'])
    npoints = _require(cfg, 'data', 'npoints', expected_type=int, min_val=1)
    svpoints = _require(cfg, 'data', 'svpoints', expected_type=int, min_val=1)
    if npoints <= svpoints:
        raise ConfigError(f"data.npoints ({npoints}) must be > data.svpoints ({svpoints})")
    _require(cfg, 'data', 'num_views', expected_type=int, min_val=1)
    _require(cfg, 'data', 'workers', expected_type=int, min_val=0)

    # MDM section
    enabled = _require(cfg, 'mdm', 'enabled', expected_type=bool)
    if enabled:
        _require(cfg, 'mdm', 'views', expected_type=int, min_val=1)
        multiplier = _require(cfg, 'mdm', 'multiplier', expected_type=(int, float), min_val=0)
        if multiplier == 0:
            raise ConfigError("mdm.multiplier must be > 0 when MDM is enabled")
        _require(cfg, 'mdm', 'latent_multiplier', expected_type=int, min_val=1)
        _require(cfg, 'mdm.vae', 'output_channels', expected_type=int, min_val=1)
        _require(cfg, 'mdm.vae', 'encoder_dropout', expected_type=(int, float), min_val=0, max_val=1)
        _require(cfg, 'mdm.vae', 'decoder_dropout', expected_type=(int, float), min_val=0, max_val=1)
        _require(cfg, 'mdm.vae', 'encoder_feature_transform', expected_type=bool)
        _require(cfg, 'mdm.vae', 'use_kl_loss', expected_type=bool)
        _require(cfg, 'mdm.vae', 'kl_weight', expected_type=(int, float), min_val=0)
    else:
        cfg.mdm.views = 0
        cfg.mdm.multiplier = 0
        cfg.mdm.latent_multiplier = 0

    # JMTP section
    _require(cfg, 'jmtp', 'enabled', expected_type=bool)

    # View-count cross-check: the dataset only exposes max_views partial views
    # per object, and the trainer indexes views by max(num_views, mdm.views).
    dataset_max_views = {'pcn': 8, 'mvp': 26}[dataset]
    max_views = cfg.data.get('max_views') or dataset_max_views
    required_views = max(cfg.data.num_views, cfg.mdm.views)
    if required_views > max_views:
        raise ConfigError(
            f"max(data.num_views, mdm.views) = {required_views} exceeds "
            f"data.max_views = {max_views} (dataset '{dataset}'); "
            f"lower the view counts or raise data.max_views if the dataset has more views"
        )

    # Model section
    _require(cfg, 'model', 'nc', expected_type=int, min_val=1)
    _require(cfg, 'model', 'embed_dim', expected_type=int, min_val=1)
    _require(cfg, 'model', 'attention', expected_type=bool)
    _require(cfg, 'model', 'dropout', expected_type=(int, float), min_val=0, max_val=1)
    _require(cfg, 'model.backbone', 'name', expected_type=str, choices=['pvcnn2'])
    _require(cfg, 'model.backbone', 'width_multiplier', expected_type=(int, float), min_val=0)
    _require(cfg, 'model.backbone', 'voxel_resolution_multiplier', expected_type=(int, float), min_val=0)

    # Diffusion section
    _require(cfg, 'diffusion', 'beta_start', expected_type=(int, float), min_val=0)
    _require(cfg, 'diffusion', 'beta_end', expected_type=(int, float), min_val=0)
    _require(cfg, 'diffusion', 'schedule_type', expected_type=str,
             choices=['linear', 'warm0.1', 'warm0.2', 'warm0.5'])
    _require(cfg, 'diffusion', 'time_num', expected_type=int, min_val=1)
    _require(cfg, 'diffusion', 'loss_type', expected_type=str, choices=['mse', 'kl'])
    _require(cfg, 'diffusion', 'model_mean_type', expected_type=str, choices=['eps'])
    _require(cfg, 'diffusion', 'model_var_type', expected_type=str,
             choices=['fixedsmall', 'fixedlarge'])
    _require(cfg, 'diffusion', 'sampler', expected_type=str, choices=['ddpm', 'ddim'])
    ddim_steps = _require(cfg, 'diffusion', 'ddim_steps', expected_type=int, min_val=1)
    if ddim_steps > cfg.diffusion.time_num:
        raise ConfigError(
            f"diffusion.ddim_steps ({ddim_steps}) must be <= diffusion.time_num "
            f"({cfg.diffusion.time_num})"
        )
    _require(cfg, 'diffusion', 'ddim_eta', expected_type=(int, float), min_val=0, max_val=1)

    # Training section
    _require(cfg, 'train', 'bs', expected_type=int, min_val=1)
    _require(cfg, 'train', 'niter', expected_type=int, min_val=1)
    _require(cfg, 'train', 'lr', expected_type=(int, float), min_val=0)
    _require(cfg, 'train', 'beta1', expected_type=(int, float), min_val=0, max_val=1)
    _require(cfg, 'train', 'decay', expected_type=(int, float), min_val=0)
    _require(cfg, 'train', 'lr_gamma', expected_type=(int, float), min_val=0, max_val=1)
    if cfg.train.completion_loss.get('enabled', False):
        _require(
            cfg, 'train.completion_loss', 'type',
            expected_type=str, choices=['cd', 'emd']
        )
        _require(
            cfg, 'train.completion_loss', 'weight',
            expected_type=(int, float), min_val=0
        )

    # Test section
    _require(cfg, 'test', 'bs', expected_type=int, min_val=1)
    _require(cfg, 'test', 'metrics_bs', expected_type=int, min_val=1)
    _require(cfg, 'test', 'mode', expected_type=str, choices=['test', 'visualize'])
    _require(cfg, 'test', 'sep', expected_type=bool)

    # Distributed section
    _require(cfg, 'distributed', 'distribution_type', expected_type=str,
             choices=['multi', 'single', None])
    _require(cfg, 'distributed', 'world_size', expected_type=int, min_val=1)

    return cfg
