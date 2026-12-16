# Development Guide

## Adding a new dataset

1. Create a class inheriting from `datasets.base.BasePointCloudDataset` in `datasets/`.
2. Implement `__len__` and `__getitem__` returning:
   - `partial_point`: `(V, svpoints, 3)`
   - `complete_point`: `(npoints, 3)`
   - `idx`: int
   - `metadata`: dict
3. Register it in `datasets.data_utils.build_dataset`.
4. Add an example config or command-line option in `train.py` / `test.py`.

## Adding a new denoising backbone

1. Implement `MyBackbone(nn.Module)` with:
   - `forward(input, t) -> features [B, C, N]`
2. Add a factory branch in `model.factory.build_backbone`.
3. Expose `out_channels` as an attribute so `PointCloudCompletionHead` can use it.

For PVCNN2, the U-Net topology (`sa_blocks` / `fp_blocks`), channel width multiplier,
and voxel resolution multiplier can be overridden directly in `configs/default.yaml`.

## Adding a new latent module

1. Implement `MyLatentModule(nn.Module)` with a deterministic or VAE-style encoder/decoder.
2. Expose `output_channels` as an attribute so `PointCloudCompletionHead` can use it.
3. Add a factory branch in `model.factory.build_latent_module`.
4. Expose any tunable hyperparameters under `configs/default.yaml` (e.g. `mdm.vae.*`).

## Adding a new condition type

1. Modify or subclass `model.condition_assembler.ConditionAssembler`.
2. Ensure it produces a tensor compatible with the backbone input channels.

## Configuration-driven design

Core modules should read from structured config, not flat argparse-style attributes:

```python
cfg.data.num_views       # not cfg.num_views
cfg.mdm.multiplier       # not cfg.MDM_multiplier
cfg.diffusion.time_num   # not cfg.time_num
```

## Code style

- Use English names and docstrings for new code.
- Avoid hard-coded paths; put them in `configs/default.yaml`.
- Keep experimental variants in a separate branch or directory.
- Do not add date-suffix filenames to the main tree.

## Testing changes

Run syntax checks before committing:

```bash
python -m py_compile train.py test.py
python -m py_compile engine/*.py model/*.py model/*/*.py datasets/*.py utils/*.py metrics/*.py
```

For a quick smoke test:

```bash
python train.py --dataset mvp --category chair --niter 1 --bs 2 --workers 0
```

If CUDA extensions are unavailable, the code will fall back to pure PyTorch CD with a warning.
