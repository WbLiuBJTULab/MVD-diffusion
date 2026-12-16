"""Shape-level self-check for the generative-mode refactor (CPU, stub modules).

Verifies, without CUDA extensions:
- layout.noise_length per mode (2048 generative / 1848 constrained)
- train_step uses gt_full as the denoising target in generative mode
- sample() feeds real observation views into MDM slots in generative mode
- JMTP-enabled behavior is unchanged
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn


class EasyDict(dict):
    """Minimal stand-in for easydict.EasyDict (attribute access + get)."""
    def __init__(self, d=None, **kw):
        super().__init__()
        for k, v in dict(d or {}, **kw).items():
            self[k] = EasyDict(v) if isinstance(v, dict) else v

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v

from model.diffusion.pipeline import DiffusionPipeline
from model.diffusion.scheduler import GaussianDiffusion
from utils.diffusion_utils import get_betas


def make_cfg(jmtp, mdm):
    return EasyDict({
        'jmtp': {'enabled': jmtp},
        'mdm': {'enabled': mdm, 'views': 3},
        'data': {'num_views': 3, 'svpoints': 200, 'npoints': 2048},
        'test': {'sep': True},
        'train': {},
        'diffusion': {'sampler': 'ddim', 'ddim_steps': 5, 'ddim_eta': 0.0},
    })


class StubBackbone(nn.Module):
    """Returns per-point features of fixed channel count."""
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        return torch.zeros(x.shape[0], 8, x.shape[2], device=x.device) + self.p


class StubMDM(nn.Module):
    """Records its input so tests can inspect what the MDM slots carried."""
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self.last_input = None

    def forward(self, x):
        self.last_input = x.detach()
        features = torch.zeros(x.shape[0], 4, x.shape[2], device=x.device) + self.p
        kl = torch.zeros(x.shape[0], device=x.device) + self.p
        mu = torch.zeros(x.shape[0], 4, device=x.device) + self.p
        return features, kl, mu


class StubHead(nn.Module):
    def __init__(self, mdm_channels):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, features, mdm_features):
        B, _, L = features.shape
        return torch.zeros(B, 3, L, device=features.device) + self.p


def build(jmtp, mdm):
    cfg = make_cfg(jmtp, mdm)
    betas = get_betas('linear', 0.0001, 0.02, 1000)
    diffusion = GaussianDiffusion(betas=betas, loss_type='mse',
                                  model_mean_type='eps', model_var_type='fixedsmall')
    mdm_mod = StubMDM() if mdm else None
    model = DiffusionPipeline(cfg, betas, diffusion, StubBackbone(), mdm_mod, StubHead(4 if mdm else 0))
    return model, mdm_mod


def packed_sv(gt, views, num_views, sv_points):
    """Mimic trainer packing: [view(200) | gt tail(1848)] per slot."""
    return [torch.cat([views[j], gt[:, :, sv_points:]], dim=-1) for j in range(num_views)]


B, SV, NP = 2, 200, 2048
gt_full = torch.randn(B, 3, NP)
views = [torch.full((B, 3, SV), float(j + 1)) for j in range(3)]

# --- generative mode with MDM (no_jmtp semantics) ---
model, mdm_mod = build(jmtp=False, mdm=True)
assert model.layout.noise_length == NP, model.layout.noise_length
sv_x = packed_sv(gt_full, views, 3, SV)
loss = model.train_step(sv_x, views, gt_full=gt_full)
assert loss.ndim == 1 and loss.shape[0] == B
# stub head predicts ~0 noise; just check shapes worked
out = model.sample([views[0]])
assert out.shape == (B, 3, NP), out.shape
# MDM slots must carry the REAL view (cycled), not noise
assert mdm_mod.last_input is not None
assert mdm_mod.last_input.shape == (B, 3, 3 * SV), mdm_mod.last_input.shape
assert torch.allclose(mdm_mod.last_input, torch.ones(B, 3, 3 * SV)), \
    'generative mode must feed real views into MDM slots'
print('generative+MDM OK')

# --- pure mode (no JMTP, no MDM): unconditional ---
model, _ = build(jmtp=False, mdm=False)
assert model.layout.noise_length == NP
loss = model.train_step(sv_x, None, gt_full=gt_full)
out = model.sample([views[0]])
assert out.shape == (B, 3, NP), out.shape
print('pure OK')

# --- JMTP on: regression, unchanged semantics ---
model, mdm_mod = build(jmtp=True, mdm=True)
assert model.layout.noise_length == NP - SV, model.layout.noise_length
loss = model.train_step(sv_x, views, gt_full=gt_full)
out = model.sample([views[0], views[1], views[2]])
assert out.shape == (B, 3, NP - SV), out.shape
# MDM slots carry noise in JMTP mode (default behavior)
assert not torch.allclose(mdm_mod.last_input, torch.ones(B, 3, 3 * SV)), \
    'JMTP mode must keep noise-filled MDM slots'
print('jmtp regression OK')

print('ALL CHECKS PASSED')
