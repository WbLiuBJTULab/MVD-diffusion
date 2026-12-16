"""Smoke test for the v3 bandwidth pack (latent 240, feat map 64x200).

Injects a fake `modules` package exposing the real pure-torch pieces and
dummies for the CUDA-backed names, then exercises the real factory/mdm/head code.
"""
import importlib.util
import os
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_real(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- fake `modules` package -------------------------------------------------
fake = types.ModuleType('modules')
fake.__path__ = []
pu = _load_real('modules.pointnet_utils', os.path.join(ROOT, 'modules', 'pointnet_utils.py'))
sml = _load_real('modules.shared_mlp', os.path.join(ROOT, 'modules', 'shared_mlp.py'))
for n in ('STN3d', 'STNkd', 'PointNetfeat', 'PointNetCls', 'PointNetDenseCls'):
    setattr(fake, n, getattr(pu, n))
fake.SharedMLP = sml.SharedMLP


class _Dummy(torch.nn.Module):
    def __init__(self, *a, **k):
        super().__init__()


for n in ('BallQuery', 'FrustumPointNetLoss', 'KLLoss', 'PointNetAModule',
          'PointNetSAModule', 'PointNetSAModule_og', 'PointNetFPModule',
          'PointNetFPModule_og', 'PVConv', 'PVConv_og', 'Attention', 'Swish',
          'PVConvReLU', 'SE3d', 'Voxelization'):
    setattr(fake, n, _Dummy)
sys.modules['modules'] = fake

# --- real code under test ----------------------------------------------------
from utils.config import load_config
from model.factory import build_latent_module, build_completion_head


def check(cfg_path, want_latent, want_sv):
    cfg = load_config(cfg_path)
    mdm = build_latent_module(cfg)
    sv = int(cfg.mdm.multiplier * cfg.data.svpoints)
    latent = cfg.mdm.views * cfg.mdm.latent_multiplier
    assert sv == want_sv, f'{cfg_path}: sv_points={sv}, want {want_sv}'
    assert latent == want_latent, f'{cfg_path}: latent={latent}, want {want_latent}'

    x = torch.randn(2, 3, cfg.mdm.views * cfg.data.svpoints)
    feat, kl, mu = mdm(x)
    assert feat.shape == (2, 64, want_sv), f'feat {feat.shape}'
    assert torch.isfinite(feat).all() and torch.isfinite(kl).all()

    head = build_completion_head(cfg, backbone_out_channels=64,
                                 latent_channels=64)
    bb = torch.randn(2, 64, 2048)
    out = head(bb, feat)
    assert out.shape == (2, 3, 2048), f'head out {out.shape}'
    assert torch.isfinite(out).all()
    print(f'OK {cfg_path}: latent={latent} feat_map=64x{sv} '
          f'params={sum(p.numel() for p in mdm.parameters()) / 1e6:.2f}M '
          f'head fusion w/ N_mdm={want_sv} -> {tuple(out.shape)}')


check('configs/mvp_chair_jmtp1_mdm_v3.yaml', 240, 200)
check('configs/mvp_chair_jmtp1_mdm_v2.yaml', 60, 50)   # regression: unchanged

# config parse of the ddim variant + placeholder sanity
cfg = load_config('configs/mvp_chair_jmtp1_mdm_v3_ddim.yaml')
assert cfg.diffusion.sampler == 'ddim'
assert cfg.test.num_input_views == 3
assert cfg.mdm.multiplier == 1.0 and cfg.mdm.latent_multiplier == 80
assert cfg.mdm.pretrained == 'MDM_PRETRAINED_PLACEHOLDER'
print('OK configs/mvp_chair_jmtp1_mdm_v3_ddim.yaml (ddim, multi-view protocol)')
print('SMOKE PASS')
