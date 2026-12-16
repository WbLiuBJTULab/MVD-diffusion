"""Sanity check: the recon head reads the decoder (conditioning) features, so
the CD anchor must backprop into both decoder and encoder.

Run: python tools/_selfcheck_recon_from_features.py
"""
import importlib.util
import os
import sys
import types

import torch
import torch.nn as nn

# Stub `modules` (PointNetfeat/STN3d pull in compiled CUDA extensions).
stub = types.ModuleType('modules')


class _PointNetfeat(nn.Module):
    def __init__(self, global_feat=True, feature_transform=False):
        super().__init__()
        self.proj = nn.Linear(3, 1024)

    def forward(self, x):
        return self.proj(x.amax(dim=-1)), None, None  # [B,3,N] -> [B,1024]


class _STN3d(nn.Module):
    pass


stub.PointNetfeat = _PointNetfeat
stub.STN3d = _STN3d
sys.modules['modules'] = stub

spec = importlib.util.spec_from_file_location(
    'mdm', os.path.join(os.path.dirname(__file__), '..', 'model', 'latent', 'mdm.py'))
mdm_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdm_mod)

m = mdm_mod.MDMLatentModule(60, 200, output_channels=64, recon_points=200)
x = torch.randn(4, 3, 600)

# 1) 4-tuple path with recon
feats, kl, mu, pred = m(x, with_recon=True)
assert feats.shape == (4, 64, 200), feats.shape
assert pred.shape == (4, 200, 3), pred.shape
assert kl.shape == (4,) and mu.shape == (4, 60)

# 2) anchor gradient flows through decoder AND encoder
loss = pred.square().mean()
loss.backward()
dec_g = m.decoder.output_layer.weight.grad
enc_g = m.encoder.fc3.weight.grad
assert dec_g is not None and dec_g.abs().sum() > 0, 'decoder not anchored'
assert enc_g is not None and enc_g.abs().sum() > 0, 'encoder not anchored'

# 3) backward-compatible 3-tuple path
m.zero_grad()
out = m(x)
assert isinstance(out, tuple) and len(out) == 3

# 4) state-dict shape filtering against an OLD (z-reading) recon head
old_head = nn.Sequential(nn.Linear(60, 256), nn.ReLU(),
                         nn.Linear(256, 512), nn.ReLU(),
                         nn.Linear(512, 200 * 3))
old_state = {}
for k, v in m.state_dict().items():
    old_state[k] = v
for i, layer in enumerate(old_head):
    if isinstance(layer, nn.Linear):
        old_state[f'recon_head.{i*2}.weight'] = layer.weight  # [256,60] etc.
        old_state[f'recon_head.{i*2}.bias'] = layer.bias
target_sd = m.state_dict()
kept = {k: v for k, v in old_state.items()
        if not (k in target_sd and target_sd[k].shape != v.shape)}
skipped = [k for k in old_state if k not in kept]
m.load_state_dict(kept, strict=False)
assert any('recon_head' in k for k in skipped), 'old head keys must be skipped'
assert all('encoder' not in k and 'decoder' not in k for k in skipped), \
    f'encoder/decoder keys must load, got skipped: {skipped}'

print('ok: recon-from-features; grads to decoder+encoder; 3-tuple compat; '
      f'shape filter skips {len(skipped)} old recon_head keys')
