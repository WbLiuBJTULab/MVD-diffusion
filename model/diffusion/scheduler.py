"""Generic DDPM/DDIM scheduler independent of data layout or multi-view semantics.

Implements the forward process, posterior, and sampling loops for a generic
tensor x.
"""
import numpy as np
import torch
from torch.distributions import Normal


def _extract(a, t, x_shape):
    """Extract coefficients at timesteps and reshape for broadcasting."""
    bs, = t.shape
    assert x_shape[0] == bs
    out = torch.gather(a.to(t.device), 0, t)
    assert out.shape == torch.Size([bs])
    return out.reshape([bs] + [1] * (len(x_shape) - 1))


def normal_kl(mean1, logvar1, mean2, logvar2):
    """KL divergence between two normal distributions."""
    return 0.5 * (
        -1.0 + logvar2 - logvar1
        + torch.exp(logvar1 - logvar2)
        + (mean1 - mean2) ** 2 * torch.exp(-logvar2)
    )


def discretized_gaussian_log_likelihood(x, *, means, log_scales):
    """Log likelihood for discretized Gaussian."""
    assert x.shape == means.shape == log_scales.shape
    px0 = Normal(torch.zeros_like(means), torch.ones_like(log_scales))

    centered_x = x - means
    inv_stdv = torch.exp(-log_scales)
    plus_in = inv_stdv * (centered_x + 0.5)
    cdf_plus = px0.cdf(plus_in)
    min_in = inv_stdv * (centered_x - 0.5)
    cdf_min = px0.cdf(min_in)
    log_cdf_plus = torch.log(torch.max(cdf_plus, torch.ones_like(cdf_plus) * 1e-12))
    log_one_minus_cdf_min = torch.log(torch.max(1. - cdf_min, torch.ones_like(cdf_min) * 1e-12))
    cdf_delta = cdf_plus - cdf_min

    log_probs = torch.where(
        x < 0.001, log_cdf_plus,
        torch.where(x > 0.999, log_one_minus_cdf_min,
                    torch.log(torch.max(cdf_delta, torch.ones_like(cdf_delta) * 1e-12)))
    )
    assert log_probs.shape == x.shape
    return log_probs


class GaussianDiffusion:
    """Generic Gaussian diffusion scheduler.

    Args:
        betas: 1-D numpy array of beta values.
        loss_type: 'mse' or 'kl'.
        model_mean_type: 'eps' (predict noise).
        model_var_type: 'fixedsmall' or 'fixedlarge'.
    """

    def __init__(self, betas, loss_type, model_mean_type, model_var_type):
        self.loss_type = loss_type
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type

        assert isinstance(betas, np.ndarray)
        betas = betas.astype(np.float64)
        assert (betas > 0).all() and (betas <= 1).all()
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)

        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.betas = torch.from_numpy(betas).float()
        self.alphas_cumprod = torch.from_numpy(alphas_cumprod).float()
        self.alphas_cumprod_prev = torch.from_numpy(alphas_cumprod_prev).float()

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).float()
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod).float()
        self.log_one_minus_alphas_cumprod = torch.log(1. - self.alphas_cumprod).float()
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod).float()
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod - 1.).float()

        betas_t = torch.from_numpy(betas).float()
        alphas_t = torch.from_numpy(alphas).float()
        posterior_variance = betas_t * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_variance = posterior_variance
        self.posterior_log_variance_clipped = torch.log(
            torch.max(posterior_variance, 1e-20 * torch.ones_like(posterior_variance))
        )
        self.posterior_mean_coef1 = betas_t * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(alphas_t) / (1. - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion: q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def q_mean_variance(self, x_start, t):
        mean = _extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        variance = _extract(1. - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """Posterior q(x_{t-1} | x_t, x_0)."""
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def p_mean_variance(self, denoise_fn, x_t, t, clip_denoised=True, return_pred_xstart=False):
        """Compute p(x_{t-1} | x_t) using the learned denoising function.

        denoise_fn(x_t, t) -> predicted noise of the same shape as x_t.
        """
        model_output = denoise_fn(x_t, t)

        if self.model_var_type in ['fixedsmall', 'fixedlarge']:
            model_variance, model_log_variance = {
                'fixedlarge': (
                    self.betas.to(x_t.device),
                    torch.log(torch.cat([self.posterior_variance[1:2], self.betas[1:]])).to(x_t.device),
                ),
                'fixedsmall': (
                    self.posterior_variance.to(x_t.device),
                    self.posterior_log_variance_clipped.to(x_t.device),
                ),
            }[self.model_var_type]
            model_variance = _extract(model_variance, t, x_t.shape) * torch.ones_like(model_output)
            model_log_variance = _extract(model_log_variance, t, x_t.shape) * torch.ones_like(model_output)
        else:
            raise NotImplementedError(self.model_var_type)

        if self.model_mean_type == 'eps':
            x_recon = self._predict_xstart_from_eps(x_t, t, model_output)
            if clip_denoised:
                x_recon = torch.clamp(x_recon, -1., 1.)
            model_mean, _, _ = self.q_posterior_mean_variance(x_start=x_recon, x_t=x_t, t=t)
        else:
            raise NotImplementedError(self.model_mean_type)

        assert model_mean.shape == x_recon.shape
        assert model_variance.shape == model_log_variance.shape
        if return_pred_xstart:
            return model_mean, model_variance, model_log_variance, x_recon
        return model_mean, model_variance, model_log_variance

    def p_sample(self, denoise_fn, x_t, t, noise_fn=torch.randn, clip_denoised=True, return_pred_xstart=False):
        """Sample x_{t-1} from the model."""
        model_mean, _, model_log_variance, pred_xstart = self.p_mean_variance(
            denoise_fn, x_t, t, clip_denoised=clip_denoised, return_pred_xstart=True
        )
        noise = noise_fn(size=model_mean.shape, dtype=model_mean.dtype, device=model_mean.device)
        nonzero_mask = torch.reshape(
            1 - (t == 0).float(),
            [x_t.shape[0]] + [1] * (len(model_mean.shape) - 1)
        )
        sample = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
        return (sample, pred_xstart) if return_pred_xstart else sample

    def p_losses(self, denoise_fn, x_start, t, noise=None):
        """Training loss.

        denoise_fn(x_t, t) -> predicted noise of the same shape as x_start.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)

        if self.loss_type == 'mse':
            eps_recon = denoise_fn(x_t, t)
            losses = ((noise - eps_recon) ** 2).mean(dim=list(range(1, len(noise.shape))))
        elif self.loss_type == 'kl':
            losses = self._vb_terms_bpd(denoise_fn, x_start, x_t, t)
        else:
            raise NotImplementedError(self.loss_type)

        assert losses.shape == torch.Size([x_start.shape[0]])
        return losses

    def _vb_terms_bpd(self, denoise_fn, x_start, x_t, t, clip_denoised=False):
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )
        model_mean, _, model_log_variance = self.p_mean_variance(
            denoise_fn, x_t, t, clip_denoised=clip_denoised
        )
        kl = normal_kl(true_mean, true_log_variance_clipped, model_mean, model_log_variance)
        kl = kl.mean(dim=list(range(1, len(model_mean.shape)))) / np.log(2.)
        return kl

    @torch.no_grad()
    def p_sample_loop(self, denoise_fn, shape, device, noise_fn=torch.randn,
                      clip_denoised=True, keep_running=False, save_callback=None):
        """Generate a sample by iteratively denoising from x_T to x_0.

        Args:
            denoise_fn: callable (x_t, t) -> predicted noise.
            shape: shape of x_t (e.g. [B, C, N]).
            device: torch device.
            noise_fn: noise sampling function.
            clip_denoised: whether to clip the predicted x_0.
            keep_running: if True, run for 2x timesteps.
            save_callback: optional callable(step_t, x_t) invoked at each step.
        """
        assert isinstance(shape, (tuple, list))
        x_t = noise_fn(size=shape, dtype=torch.float, device=device)
        total_steps = len(self.betas) if keep_running else self.num_timesteps

        for t in reversed(range(total_steps)):
            t_batch = torch.empty(shape[0], dtype=torch.int64, device=device).fill_(t)
            x_t = self.p_sample(
                denoise_fn=denoise_fn,
                x_t=x_t,
                t=t_batch,
                noise_fn=noise_fn,
                clip_denoised=clip_denoised,
            )
            if save_callback is not None:
                save_callback(t, x_t)

        return x_t

    def ddim_sample(self, denoise_fn, x_t, t, prev_t, eta=0.0, noise_fn=torch.randn,
                    clip_denoised=True, return_pred_xstart=False):
        """One DDIM reverse step from timestep t to prev_t.

        Args:
            denoise_fn: callable (x_t, t) -> predicted noise.
            x_t: current noisy sample.
            t: int64 tensor of current timesteps [B].
            prev_t: int64 tensor of previous timesteps [B]; use -1 for the final
                step (alpha_bar_prev = 1, i.e. jump directly to x_0).
            eta: 0.0 = deterministic DDIM, 1.0 = DDPM-like stochasticity.
            noise_fn: noise sampling function (only used when eta > 0).
            clip_denoised: whether to clip the predicted x_0.
            return_pred_xstart: also return the predicted x_0.
        """
        model_output = denoise_fn(x_t, t)
        pred_xstart = self._predict_xstart_from_eps(x_t, t, model_output)
        if clip_denoised:
            pred_xstart = torch.clamp(pred_xstart, -1., 1.)

        # alpha_bar at prev_t; prev_t == -1 means alpha_bar_prev == 1.
        alphas_cumprod_prev = torch.cat([
            torch.ones(1, dtype=self.alphas_cumprod.dtype),
            self.alphas_cumprod,
        ]).to(x_t.device)
        a_t = _extract(self.alphas_cumprod, t, x_t.shape)
        a_prev = _extract(alphas_cumprod_prev, prev_t + 1, x_t.shape)

        # sigma = eta * sqrt((1-a_prev)/(1-a_t)) * sqrt(1 - a_t/a_prev)
        sigma = eta * torch.sqrt(
            (1. - a_prev) / (1. - a_t) * torch.clamp(1. - a_t / a_prev, min=0.)
        )
        # Direction pointing to x_t: sqrt(1 - a_prev - sigma^2) * eps
        dir_xt = torch.sqrt(torch.clamp(1. - a_prev - sigma ** 2, min=0.)) * model_output
        x_prev = torch.sqrt(a_prev) * pred_xstart + dir_xt

        if eta > 0:
            nonzero_mask = torch.reshape(
                (prev_t >= 0).float(),
                [x_t.shape[0]] + [1] * (len(x_t.shape) - 1)
            )
            noise = noise_fn(size=x_t.shape, dtype=x_t.dtype, device=x_t.device)
            x_prev = x_prev + nonzero_mask * sigma * noise

        return (x_prev, pred_xstart) if return_pred_xstart else x_prev

    @torch.no_grad()
    def ddim_sample_loop(self, denoise_fn, shape, device, steps=100, eta=0.0,
                         noise_fn=torch.randn, clip_denoised=True, save_callback=None):
        """Generate a sample with the DDIM sampler over `steps` timesteps.

        Uses a uniform subsequence of the original timesteps and iterates from
        high to low noise. save_callback(step_t, x_t) matches p_sample_loop.
        """
        assert isinstance(shape, (tuple, list))
        assert 1 <= steps <= self.num_timesteps
        # Uniform subsequence; when steps does not divide num_timesteps, keep
        # the last `steps` entries (highest-noise steps matter most).
        stride = self.num_timesteps // steps
        timesteps = list(range(0, self.num_timesteps, stride))[-steps:]
        assert len(timesteps) == steps

        x_t = noise_fn(size=shape, dtype=torch.float, device=device)
        for i in reversed(range(steps)):
            t = timesteps[i]
            prev_t = timesteps[i - 1] if i > 0 else -1
            t_batch = torch.empty(shape[0], dtype=torch.int64, device=device).fill_(t)
            prev_t_batch = torch.empty(shape[0], dtype=torch.int64, device=device).fill_(prev_t)
            x_t = self.ddim_sample(
                denoise_fn=denoise_fn,
                x_t=x_t,
                t=t_batch,
                prev_t=prev_t_batch,
                eta=eta,
                noise_fn=noise_fn,
                clip_denoised=clip_denoised,
            )
            if save_callback is not None:
                save_callback(t, x_t)

        return x_t

    def prior_kl(self, x_start):
        """KL of q(x_T | x_0) against the prior."""
        B = x_start.shape[0]
        t = torch.empty(B, dtype=torch.int64, device=x_start.device).fill_(self.num_timesteps - 1)
        qt_mean, _, qt_log_variance = self.q_mean_variance(x_start, t)
        kl_prior = normal_kl(
            mean1=qt_mean, logvar1=qt_log_variance,
            mean2=torch.tensor([0.], device=x_start.device),
            logvar2=torch.tensor([0.], device=x_start.device),
        )
        assert kl_prior.shape == x_start.shape
        return kl_prior.mean(dim=list(range(1, len(kl_prior.shape)))) / np.log(2.)

    @torch.no_grad()
    def calc_bpd_loop(self, denoise_fn, x_start, clip_denoised=True):
        """Compute variational lower bound over all timesteps (diagnostic only)."""
        B, T = x_start.shape[0], self.num_timesteps
        vals_bt = torch.zeros([B, T], device=x_start.device)
        mse_bt = torch.zeros([B, T], device=x_start.device)

        for t in reversed(range(T)):
            t_b = torch.empty(B, dtype=torch.int64, device=x_start.device).fill_(t)
            x_t = self.q_sample(x_start, t_b)
            new_vals_b = self._vb_terms_bpd(
                denoise_fn, x_start, x_t, t_b, clip_denoised=clip_denoised
            )
            pred_xstart = self._predict_xstart_from_eps(
                x_t, t_b, denoise_fn(x_t, t_b)
            )
            new_mse_b = ((pred_xstart - x_start) ** 2).mean(
                dim=list(range(1, len(pred_xstart.shape)))
            )
            assert new_vals_b.shape == new_mse_b.shape == torch.Size([B])
            mask_bt = t_b[:, None] == torch.arange(T, device=t_b.device)[None, :].float()
            vals_bt = vals_bt * (~mask_bt) + new_vals_b[:, None] * mask_bt
            mse_bt = mse_bt * (~mask_bt) + new_mse_b[:, None] * mask_bt

        prior_bpd_b = self.prior_kl(x_start)
        total_bpd_b = vals_bt.sum(dim=1) + prior_bpd_b
        assert vals_bt.shape == mse_bt.shape == torch.Size([B, T])
        assert total_bpd_b.shape == prior_bpd_b.shape == torch.Size([B])
        return total_bpd_b.mean(), vals_bt.mean(), prior_bpd_b.mean(), mse_bt.mean()
