"""End-to-end diffusion pipeline for multi-view point cloud completion.

Assembles the layout, condition assembler, diffusion scheduler, denoising
backbone, optional MDM latent module, and completion head into one model.
"""
import os
import torch
import torch.nn as nn

from model.diffusion.layout import PointCloudLayout
from model.condition_assembler import ConditionAssembler
from utils.visualize import export_to_pc_batch, visualize_pointcloud_hq


def get_gradient_norm(net):
    """Compute parameter norm and gradient norm for logging."""
    p_norm = torch.sqrt(sum(torch.sum(p ** 2) for p in net.parameters()))
    grad_norm = torch.sqrt(
        sum(torch.sum(p.grad ** 2) for p in net.parameters() if p.grad is not None)
    )
    return p_norm, grad_norm


def _split_view_tensor(view_tensor, num_views):
    """Split [B*V, C, N] into a list of V tensors [B, C, N]."""
    batch_size = view_tensor.shape[0] // num_views
    return [view_tensor[i * batch_size:(i + 1) * batch_size] for i in range(num_views)]


class DiffusionPipeline(nn.Module):
    """Multi-view diffusion pipeline for point cloud completion.

    Args:
        cfg: structured configuration (EasyDict).
        betas: beta schedule from get_betas.
        diffusion: GaussianDiffusion instance.
        backbone: denoising backbone (e.g. PVCNN2Backbone).
        latent_module: optional latent module (e.g. MDMLatentModule).
        completion_head: head that decodes features to coordinates.
    """

    def __init__(self, cfg, betas, diffusion, backbone, latent_module, completion_head):
        super().__init__()
        self.cfg = cfg
        # JMTP: concatenate multi-view observations into the denoising input.
        self.jmtp_enabled = cfg.get('jmtp', {}).get('enabled', True)
        # SEP: duplicate available views at inference when fewer than num_views.
        self.sep_enabled = cfg.test.get('sep', True)
        self.num_views = cfg.data.num_views if self.jmtp_enabled else 0
        self.mdm_views = cfg.mdm.views if cfg.mdm.enabled else 0
        self.sv_points = cfg.data.svpoints
        self.npoints = cfg.data.npoints

        self.layout = PointCloudLayout(
            num_views=self.num_views,
            mdm_views=self.mdm_views,
            sv_points=self.sv_points,
            npoints=self.npoints,
        )
        self.assembler = ConditionAssembler(self.layout)

        self.diffusion = diffusion
        self.backbone = backbone
        self.mdm_module = latent_module
        self.completion_head = completion_head

    def _extract_partial_and_complete(self, sv_x_list, gt_full=None):
        """Extract partial views and the complete denoising target.

        JMTP enabled: the target is the trailing missing-part region and the
        leading per-view regions are the partial condition. JMTP disabled
        (generative mode): the target is the full cloud (gt_full; falls back
        to sv_x_list[0] for diagnostics).
        """
        if not self.jmtp_enabled:
            complete = gt_full if gt_full is not None else sv_x_list[0]
            return None, complete
        complete = sv_x_list[0][:, :, self.sv_points:]
        partial_views = [x[:, :, :self.sv_points] for x in sv_x_list]
        return partial_views, complete

    def _denoise(self, noised_complete, t, partial_views, mdm_views=None,
                 mdm_features=None):
        """Build the backbone input and predict noise for the complete region.

        mdm_features may be precomputed by the caller (inference fixes the
        latent condition for the whole trajectory); otherwise it is computed
        from mdm_views.
        """
        if self.jmtp_enabled:
            partial_region = torch.cat(partial_views, dim=-1)
            backbone_input = torch.cat([partial_region, noised_complete], dim=-1)
        else:
            backbone_input = noised_complete
        features = self.backbone(backbone_input, t)

        if self.mdm_module is not None:
            if mdm_features is None:
                assert mdm_views is not None
                mdm_input = torch.cat(mdm_views, dim=-1)
                mdm_features, kl, mu = self.mdm_module(mdm_input)
                # Stash health stats on the pipeline (never wrapped by DataParallel).
                self._last_mdm_kl = kl
                self._last_mdm_mu_abs = mu.detach().abs().mean(dim=-1)

        predicted_noise = self.completion_head(features, mdm_features)
        # Only the trailing noise region is the denoising target.
        predicted_noise = predicted_noise[:, :, -self.layout.noise_length:]
        return predicted_noise

    def train_step(self, sv_x_list, sv_mdm_list=None, noises=None, gt_full=None,
                   completion_weight_scale=1.0, kl_weight_scale=1.0):
        """Compute training loss for one iteration.

        Args:
            sv_x_list: list of [B, 3, npoints] condition tensors.
            sv_mdm_list: list of [B, 3, npoints] MDM tensors (or None).
            noises: optional fixed noise [B, 3, noise_length].
            gt_full: full ground-truth cloud [B, 3, npoints]; required when
                JMTP is disabled, and used by the union CD loss when enabled.
            completion_weight_scale: multiplier on the completion-loss weight.
            kl_weight_scale: multiplier on the MDM KL weight.

        Returns:
            Scalar loss tensor.
        """
        partial_views, complete = self._extract_partial_and_complete(sv_x_list, gt_full)
        mdm_views = None
        if self.mdm_module is not None:
            assert sv_mdm_list is not None
            mdm_views = [x[:, :, :self.sv_points] for x in sv_mdm_list]

        B = complete.shape[0]
        t = torch.randint(0, self.diffusion.num_timesteps, size=(B,), device=complete.device)

        if noises is None:
            noises = torch.randn_like(complete)
        else:
            noises[t != 0] = torch.randn((t != 0).sum(), *noises.shape[1:]).to(noises)

        x_t = self.diffusion.q_sample(complete, t, noises)

        def denoise_fn(x_t_, t_):
            return self._denoise(x_t_, t_, partial_views, mdm_views)

        predicted_noise = denoise_fn(x_t, t)
        mse_loss = ((noises - predicted_noise) ** 2).mean(
            dim=list(range(1, len(noises.shape)))
        )
        assert mse_loss.shape == t.shape == torch.Size([B])

        total_loss = mse_loss
        completion_cfg = getattr(self.cfg.train, 'completion_loss', None)
        if (completion_cfg is not None and completion_cfg.get('enabled', False)
                and completion_weight_scale > 0):
            loss_type = completion_cfg.get('type', 'cd')
            weight = completion_cfg.get('weight', 1.0) * completion_weight_scale
            x_recon = self.diffusion._predict_xstart_from_eps(x_t, t, predicted_noise)
            # Clamp reconstructed x0 as in inference (clip_denoised) to keep the
            # 1/sqrt(alpha_bar) amplification from exploding the CD term at large t.
            x_recon = torch.clamp(x_recon, -1., 1.)
            from utils.point_cloud_loss import completion_result_loss
            # Union composition: evaluate (partial ∪ predicted missing part)
            # against the full GT, matching inference.
            if (completion_cfg.get('union', True)
                    and partial_views is not None and gt_full is not None):
                pred_for_loss = torch.cat([partial_views[0], x_recon], dim=-1)
                target_for_loss = gt_full
            else:
                pred_for_loss = x_recon
                target_for_loss = complete
            cd_loss = completion_result_loss(pred_for_loss, target_for_loss, loss_type=loss_type)
            total_loss = total_loss + weight * cd_loss
            self._last_loss_components = {
                'mse': mse_loss.detach().mean().item(),
                'cd': cd_loss.detach().item(),
            }
        else:
            self._last_loss_components = {'mse': mse_loss.detach().mean().item()}

        if self.mdm_module is not None:
            mdm_vae_cfg = getattr(self.cfg.mdm, 'vae', None)
            if mdm_vae_cfg is not None and mdm_vae_cfg.get('use_kl_loss', False):
                kl_weight = mdm_vae_cfg.get('kl_weight', 0.001) * kl_weight_scale
                # Per-sample KL [B] from the MDM forward (DataParallel-safe).
                total_loss = total_loss + kl_weight * self._last_mdm_kl
            # Health monitoring: kl -> 0 with mu -> 0 means posterior collapse.
            self._last_mdm_stats = {
                'kl': float(self._last_mdm_kl.detach().mean().item()),
                'mu': float(self._last_mdm_mu_abs.detach().mean().item()),
            }

            # Optional cross-view reconstruction loss: reconstruct a held-out
            # view from z to anchor the latent code to shared cross-view geometry.
            recon_cfg = mdm_vae_cfg.get('recon_loss', None) if mdm_vae_cfg else None
            if recon_cfg is not None and recon_cfg.get('enabled', False):
                from utils.point_cloud_loss import chamfer_distance
                weight = recon_cfg.get('weight', 0.1)
                rotations = recon_cfg.get('rotations', len(mdm_views))
                cd_terms = []
                for i in range(min(rotations, len(mdm_views))):
                    inp = torch.cat(
                        [mdm_views[j] for j in range(len(mdm_views)) if j != i],
                        dim=-1,
                    )
                    _, _, _, pred = self.mdm_module(inp, with_recon=True)
                    cd_terms.append(chamfer_distance(pred, mdm_views[i]))
                recon_loss = torch.stack(cd_terms).mean()
                total_loss = total_loss + weight * recon_loss
                self._last_loss_components['mdm_cd'] = float(
                    recon_loss.detach().item())

        return total_loss

    def _normalize_condition_views(self, partial_x, sep):
        """Normalize inference input into a list of num_views condition tensors.

        Args:
            partial_x: tensor [B*V, 3, sv_points] or list of [B, 3, sv_points].
            sep: if True, duplicate existing views when fewer than num_views
                are provided; if False, raise instead.

        Returns:
            List of num_views tensors [B, 3, sv_points].
        """
        if isinstance(partial_x, torch.Tensor):
            # Tensor input may already stack B*V views or be a single view.
            if (self.num_views > 1
                    and partial_x.shape[0] % self.num_views == 0
                    and partial_x.shape[0] // self.num_views >= 1):
                views = _split_view_tensor(partial_x, self.num_views)
            else:
                views = [partial_x]
        else:
            views = list(partial_x)

        if len(views) >= self.num_views:
            return views[:self.num_views]
        if not sep:
            raise ValueError(
                f"SEP disabled: inference requires {self.num_views} views, "
                f"got {len(views)}. Enable test.sep or provide more views."
            )
        # SEP: cycle through the available views to fill all condition slots.
        return [views[i % len(views)] for i in range(self.num_views)]

    def sample(self, partial_x, noise_fn=torch.randn, clip_denoised=True,
               save_dir=None, save_interval=None, sep=None):
        """Generate a complete point cloud from partial input(s).

        Args:
            partial_x: tensor [B*V, 3, sv_points] or list of [B, 3, sv_points].
                In generative mode (JMTP disabled) views condition generation
                only through the MDM slots.
            noise_fn: noise sampling function.
            clip_denoised: whether to clip predictions.
            save_dir: if provided, intermediate denoising steps are saved here.
            save_interval: save every N steps.
            sep: override for the SEP toggle (default: cfg.test.sep).

        Returns:
            [B, 3, noise_length]: the missing part when JMTP is enabled, the
            full cloud in generative mode.
        """
        if sep is None:
            sep = self.sep_enabled

        # Sampling device comes from the model; condition views are moved there.
        device = next(self.parameters()).device
        if self.jmtp_enabled:
            # Normalize first and take batch size from per-view tensors: a bare
            # tensor [B*V, 3, sv_points] is read as stacked views (use the list
            # form for a single view).
            partial_views = self._normalize_condition_views(partial_x, sep)
            partial_views = [v.to(device) for v in partial_views]
            batch_size_ref = partial_views[0]
        else:
            partial_views = None
            batch_size_ref = partial_x if isinstance(partial_x, torch.Tensor) else partial_x[0]
        batch_size = batch_size_ref.shape[0]
        channels = batch_size_ref.shape[1]

        mdm_views = None
        mdm_features = None
        if self.mdm_module is not None:
            # test.mdm_input: 'views' (real observation views, cycled) or 'noise'.
            # Default: 'noise' in JMTP mode, 'views' in generative mode.
            default_mdm_input = 'noise' if self.jmtp_enabled else 'views'
            mdm_input = self.cfg.test.get('mdm_input', default_mdm_input)
            if mdm_input == 'noise':
                mdm_views = [
                    noise_fn(size=(batch_size, channels, self.sv_points),
                             dtype=torch.float, device=device)
                    for _ in range(self.mdm_views)
                ]
            else:
                if self.jmtp_enabled:
                    # MDM slots draw from all provided input views, not the
                    # JMTP-truncated ones.
                    if isinstance(partial_x, list):
                        src = [v.to(device) for v in partial_x]
                    else:
                        # Already normalized to num_views entries, on device.
                        src = partial_views
                else:
                    src = [
                        o.to(device)
                        for o in (partial_x if isinstance(partial_x, list) else [partial_x])
                    ]
                mdm_views = [src[i % len(src)] for i in range(self.mdm_views)]
            # Draw the latent condition once per completion and keep it fixed
            # across the sampling trajectory; use_mu conditions on the posterior
            # mean instead of a sampled z.
            use_mu = bool(self.cfg.mdm.get('use_mu', False))
            mdm_features, _, _ = self.mdm_module(torch.cat(mdm_views, dim=-1),
                                                 use_mu=use_mu)

        noise_shape = (batch_size, channels, self.layout.noise_length)

        def denoise_fn(x_t, t_):
            return self._denoise(x_t, t_, partial_views, mdm_views,
                                 mdm_features=mdm_features)

        def save_callback(t, x_t):
            if save_dir is not None and save_interval is not None and save_interval > 0 and t % save_interval == 0:
                os.makedirs(save_dir, exist_ok=True)
                recon_t = x_t.detach().cpu().transpose(1, 2).contiguous()
                visualize_pointcloud_hq(
                    recon_t[0].cpu().numpy(),
                    out_file=os.path.join(save_dir, f'diffusion_step_{t}.png')
                )
                export_to_pc_batch(
                    os.path.join(save_dir, f'step_{t}'),
                    recon_t.cpu().numpy()
                )

        diffusion_cfg = self.cfg.diffusion
        sampler = diffusion_cfg.get('sampler', 'ddpm')
        if sampler == 'ddim':
            generated = self.diffusion.ddim_sample_loop(
                denoise_fn=denoise_fn,
                shape=noise_shape,
                device=device,
                steps=diffusion_cfg.get('ddim_steps', 100),
                eta=diffusion_cfg.get('ddim_eta', 0.0),
                noise_fn=noise_fn,
                clip_denoised=clip_denoised,
                save_callback=save_callback,
            )
        else:
            generated = self.diffusion.p_sample_loop(
                denoise_fn=denoise_fn,
                shape=noise_shape,
                device=device,
                noise_fn=noise_fn,
                clip_denoised=clip_denoised,
                save_callback=save_callback,
            )
        return generated

    def all_kl(self, sv_x_list, sv_mdm_list=None, clip_denoised=True, gt_full=None):
        """Compute KL diagnostics."""
        partial_views, complete = self._extract_partial_and_complete(sv_x_list, gt_full)
        mdm_views = None
        if self.mdm_module is not None:
            assert sv_mdm_list is not None, "MDM views required when MDM is enabled"
            mdm_views = [x[:, :, :self.sv_points] for x in sv_mdm_list]

        def denoise_fn(x_t, t_):
            return self._denoise(x_t, t_, partial_views, mdm_views)

        total_bpd_b, vals_bt, prior_bpd_b, mse_bt = self.diffusion.calc_bpd_loop(
            denoise_fn, complete, clip_denoised
        )
        return {
            'total_bpd_b': total_bpd_b,
            'terms_bpd': vals_bt,
            'prior_bpd_b': prior_bpd_b,
            'mse_bt': mse_bt,
        }

    def multi_gpu_wrapper(self, f):
        """Wrap trainable submodules with DataParallel / DistributedDataParallel.

        The pipeline itself is not wrapped because training calls train_step and
        sample directly, which DataParallel does not forward.
        """
        self.backbone = f(self.backbone)
        if self.mdm_module is not None:
            self.mdm_module = f(self.mdm_module)
        self.completion_head = f(self.completion_head)

    def forward(self, *args, **kwargs):
        """Forward is not used directly; use train_step or sample."""
        raise NotImplementedError("Use train_step() or sample() instead of forward()")
