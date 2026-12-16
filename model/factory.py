"""Factory functions for building model components from configuration."""
from model.backbones.pvcnn2 import PVCNN2Backbone
from model.latent.mdm import MDMLatentModule
from model.heads.completion import PointCloudCompletionHead
from model.diffusion.scheduler import GaussianDiffusion
from model.diffusion.pipeline import DiffusionPipeline


def build_backbone(cfg):
    """Build a denoising backbone from config (currently: pvcnn2)."""
    name = cfg.model.backbone.name.lower() if hasattr(cfg.model, 'backbone') and hasattr(cfg.model.backbone, 'name') else 'pvcnn2'

    if name == 'pvcnn2':
        return PVCNN2Backbone(
            embed_dim=cfg.model.embed_dim,
            use_att=cfg.model.attention,
            dropout=cfg.model.dropout,
            extra_feature_channels=0,
            width_multiplier=getattr(cfg.model.backbone, 'width_multiplier', 1),
            voxel_resolution_multiplier=getattr(cfg.model.backbone, 'voxel_resolution_multiplier', 1),
            sa_blocks=getattr(cfg.model.backbone, 'sa_blocks', None),
            fp_blocks=getattr(cfg.model.backbone, 'fp_blocks', None),
        )
    else:
        raise NotImplementedError(f"Unknown backbone: {name}")


def build_latent_module(cfg):
    """Build an optional latent module from config.

    Returns None if MDM is disabled.
    """
    if not cfg.mdm.enabled:
        return None

    name = cfg.mdm.get('latent_module', 'vae').lower()
    if name == 'vae':
        vae_cfg = cfg.mdm.get('vae', {})
        # recon_points: optional cross-view reconstruction head; defaults to
        # svpoints when recon_loss is enabled, 0 disables the head.
        recon_cfg = vae_cfg.get('recon_loss', {}) or {}
        recon_points = vae_cfg.get('recon_points') or (
            cfg.data.svpoints if recon_cfg.get('enabled', False) else 0)
        return MDMLatentModule(
            latent_dims=cfg.mdm.views * cfg.mdm.latent_multiplier,
            sv_points=int(cfg.mdm.multiplier * cfg.data.svpoints),
            output_channels=vae_cfg.get('output_channels', 64),
            encoder_dropout=vae_cfg.get('encoder_dropout', 0.3),
            decoder_dropout=vae_cfg.get('decoder_dropout', 0.3),
            encoder_feature_transform=vae_cfg.get('encoder_feature_transform', False),
            recon_points=recon_points,
        )
    else:
        raise NotImplementedError(f"Unknown latent module: {name}")


def build_completion_head(cfg, backbone_out_channels, latent_channels):
    """Build the completion head that decodes features to coordinates."""
    return PointCloudCompletionHead(
        in_channels=backbone_out_channels,
        out_channels=cfg.model.nc,
        mdm_channels=latent_channels,
    )


def build_diffusion_scheduler(cfg, betas):
    """Build the Gaussian diffusion scheduler."""
    return GaussianDiffusion(
        betas=betas,
        loss_type=cfg.diffusion.loss_type,
        model_mean_type=cfg.diffusion.model_mean_type,
        model_var_type=cfg.diffusion.model_var_type,
    )


def build_diffusion_pipeline(cfg, betas):
    """Build the full DiffusionPipeline from config."""
    backbone = build_backbone(cfg)
    latent_module = build_latent_module(cfg)
    latent_channels = (
        latent_module.output_channels if latent_module is not None else 0
    )
    completion_head = build_completion_head(cfg, backbone.out_channels, latent_channels)
    diffusion = build_diffusion_scheduler(cfg, betas)

    return DiffusionPipeline(
        cfg=cfg,
        betas=betas,
        diffusion=diffusion,
        backbone=backbone,
        latent_module=latent_module,
        completion_head=completion_head,
    )
