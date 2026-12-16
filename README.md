# A Multi-View Dependency Diffusion Model for Point Cloud Completion

Implementation of **MVD-diffusion**, a diffusion-based point cloud completion method that learns from multi-view partial scans and can infer from a single view at test time.

---

## Requirements

Recommended environment: **Ubuntu 22.04 LTS**, **Python 3.10**, **CUDA 12.1**, **RTX 4090**.

### Option A: Docker (recommended)

Use the official PyTorch devel image (ships torch 2.1.0+cu118, gcc, nvcc):

```bash
docker run --gpus all -it --name mvd \
    -v /path/to/Dataset:/data/Dataset:ro \
    -v /path/to/workspace:/workspace \
    -e MVD_DATA_ROOT=/data/Dataset \
    pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel bash

# Inside the container — keep the image's pre-installed torch, just add the rest
pip install ninja
pip install -r requirements.txt
```

### Option B: bare metal / conda

```bash
# Create a conda environment
conda create -n mvd python=3.10
conda activate mvd

# Install PyTorch 2.1.2 with CUDA 12.1
conda install pytorch==2.1.2 torchvision==0.16.2 pytorch-cuda=12.1 -c pytorch -c nvidia

# Install remaining dependencies
pip install -r requirements.txt
```

> **Important:** `requirements.txt` intentionally does not pin torch. Never let pip
> reinstall torch over the base image / conda one — a CUDA build mismatch
> (e.g. PyPI cu121 wheel vs cu118 nvcc) breaks extension compilation.

### CUDA extensions

Some metrics require CUDA extensions. Install them with:

```bash
bash scripts/install_extensions.sh
```

If PyTorchEMD fails to compile, the evaluator will fall back to CD-only mode with a warning.

---

## Data

The project supports two dataset formats out of the box:

| Format | Layout | Views |
|--------|--------|-------|
| **PCN** `.ply` | `{split}.list`, `{split}/partial/{cat}/{model}_{0..7}.ply`, `{split}/complete/{cat}/{model}.ply` | 8 train / 1 test |
| **MVP** `.h5` | `mvp_train_input.h5`, `mvp_train_gt_{npoints}pts.h5`, `mvp_test_input.h5`, `mvp_test_gt_{npoints}pts.h5`（官方下载包位于 `MVP/raw/` 子目录，`--dataroot` 需指到 `.../MVP/raw`） | 26 train / 1 test |

For GenRe-style rendered depth maps, run:

```bash
python convert_cam_params.py --dataroot DATA_DIR --mitsuba_xml_root XML_DIR
```

See `docs/data_format.md` for details.

---

## Configuration

All hyper-parameters live in `configs/default.yaml`. Command-line arguments override the YAML values. Common overrides:

```bash
--config        path to config file (default: configs/default.yaml)
--dataset       pcn | mvp
--dataroot      root data directory
--category      object category, e.g. chair
--bs            batch size
--niter         number of epochs
--lr            learning rate
--model         checkpoint path (for resume / testing)
--gpu           GPU id
--distributed   multi | single | null
```

### Feature toggles

Three components can be switched independently in `configs/default.yaml`:

```yaml
mdm:
  enabled: false   # MDM latent module (multi-view -> latent fusion).
                   # views/multiplier/latent_multiplier are zeroed automatically.

jmtp:
  enabled: false   # JMTP condition: multi-view observations concatenated into
                   # the denoising loop. false = unconditional denoising.

test:
  sep: false       # SEP: duplicate existing views when fewer than num_views
                   # observations are available at inference. false = single-view
                   # inference is rejected; provide num_views views instead.
```

With both `mdm.enabled: false` and `jmtp.enabled: false`, the model degenerates
to a plain unconditional DDPM on complete point clouds.

### Sampler selection

Sampling (inference and training-time visualization) can switch between the
ancestral DDPM sampler and the faster deterministic DDIM sampler:

```yaml
diffusion:
  sampler: ddim      # ddpm (default, time_num steps) | ddim
  ddim_steps: 100    # reverse steps when sampler is ddim (<= time_num)
  ddim_eta: 0.0      # 0.0 = deterministic DDIM, 1.0 = DDPM-like stochasticity
```

The sampler only affects sampling — training is identical, so a checkpoint
trained once can be evaluated with either sampler. Every experiment config has
a `*_ddim.yaml` sibling (e.g. `configs/mvp_chair_full_ddim.yaml`) that differs
only in these three fields.

---

## Training

```bash
# MVP
python train.py --dataset mvp --category chair --dataroot /path/to/mvp

# PCN
python train.py --dataset pcn --category chair --dataroot /path/to/pcn

# Resume
python train.py --model output/train/.../epoch_199.pth
```

One-click scripts (dataset-specific, detection-framework style) live in `tools/`. They read the dataset root from the `MVD_DATA_ROOT` environment variable (default: `/data/Dataset`):

```bash
bash tools/train_mvp_chair_full.sh    # MVP chair, full model
bash tools/train_mvp_chair_no_mdm.sh  # ablation: MDM off
bash tools/train_mvp_chair_pure.sh    # ablation: pure DDPM
bash tools/train_pcn_chair_full.sh    # PCN chair, full model
bash tools/smoke_test.sh              # quick 1-epoch sanity check
```

---

## Testing

```bash
python test.py --dataset mvp --category chair --dataroot /path/to/mvp \
    --model /path/to/epoch_xxx.pth --mode test
```

Or edit the checkpoint path in one of the generated scripts and run it:

```bash
bash tools/test_mvp_chair_full.sh       # DDPM sampling
bash tools/test_mvp_chair_full_ddim.sh  # DDIM sampling (same checkpoint)
```

Test scripts follow the naming rule `test_{dataset}_{category}_{variant}[_ddim].sh`;
each experiment config has a matching script for both samplers.

---

## Visualization

```bash
python test.py --dataset mvp --category chair --dataroot /path/to/mvp \
    --model /path/to/epoch_xxx.pth --mode visualize --save_interval 100
```

---

## Outputs

Each run creates a timestamped experiment directory (OpenPCDet-style):

```text
output/{exp_name}/{timestamp}/      # training
├── config.yaml                     # fully-resolved config snapshot (after CLI merge)
├── output.log                      # training log (mirrors console)
├── metrics.csv                     # loss / grad-norm curves
├── runs/                           # TensorBoard events
├── epoch_N.pth                     # periodic checkpoints
├── latest.pth                      # copy of the newest checkpoint (for easy resume)
└── syn/                            # sample point clouds exported every vizIter

output/test/{timestamp}/            # testing
├── config.yaml
├── output.log
├── results.txt                     # final metric summary (CD / EMD / F-score)
└── syn/                            # recon_gt.pth, ours_results.pth, sample_*/ (visualize)
```

Resume training with `--model output/{exp_name}/{timestamp}/latest.pth`.

---

## Architecture

The project is organized into modular components driven by `configs/default.yaml`:

```text
configs/default.yaml
    │
    ▼
PointCloudLayout ──► describes [partial][MDM][noise] segments
    │
    ▼
ConditionAssembler ──► packs/unpacks multi-view conditions
    │
    ▼
GaussianDiffusion ──► pure DDPM scheduler (no multi-view knowledge)
    │
    ▼
PVCNN2Backbone ──► U-Net denoising backbone
    │
    ▼
MDMLatentModule (optional) ──► VAE-based MDM feature extractor
    │
    ▼
PointCloudCompletionHead ──► decodes features to 3-D coordinates
    │
    ▼
DiffusionPipeline ──► assembles everything, exposes train_step / sample
```

This decoupling makes it easy to:
- Swap the denoising backbone (e.g. PointNet++ / Transformer).
- Toggle MDM via config.
- Add new dataset formats without touching the diffusion math.

---

## Project Structure

```text
MVD-diffusion/
├── configs/
│   ├── default.yaml              # base configuration (all options documented)
│   ├── mvp_chair_full.yaml       # MVP chair: full model (MDM + JMTP)
│   ├── mvp_chair_no_mdm.yaml     # MVP chair ablation: MDM off
│   ├── mvp_chair_no_jmtp.yaml    # MVP chair ablation: JMTP off
│   ├── mvp_chair_pure.yaml       # MVP chair ablation: MDM + JMTP off (pure DDPM)
│   └── pcn_chair_full.yaml       # PCN chair: full model
│   └── *_ddim.yaml               # DDIM-sampler variant of each experiment config
├── datasets/
│   ├── base.py                   # BasePointCloudDataset
│   ├── data_utils.py             # build_dataset / build_dataloader
│   └── shapenet.py               # ShapeNetPCNDataset + ShapeNetMVPDataset
├── model/
│   ├── backbones/
│   │   └── pvcnn2.py             # PVCNN2Backbone
│   ├── diffusion/
│   │   ├── scheduler.py          # GaussianDiffusion (DDPM + DDIM samplers)
│   │   ├── pipeline.py           # DiffusionPipeline (end-to-end model)
│   │   └── layout.py             # PointCloudLayout
│   ├── heads/
│   │   └── completion.py         # PointCloudCompletionHead
│   ├── latent/
│   │   └── mdm.py                # MDMLatentModule
│   ├── condition_assembler.py    # ConditionAssembler
│   └── factory.py                # build_diffusion_pipeline factory
├── modules/                      # PVCNN / PointNet building blocks
├── metrics/
│   └── evaluation_metrics.py     # CD / EMD / F-score / MMD / COV / 1-NN
├── engine/
│   ├── trainer.py                # run_training
│   └── tester.py                 # evaluate_reconstruction / evaluate_saved_results
├── utils/
│   ├── config.py                 # YAML config loader
│   ├── config_validator.py       # config validation / defaults
│   ├── diffusion_utils.py        # beta schedules
│   ├── experiment_utils.py       # logging / output dirs / seeds
│   ├── loggers.py                # TensorBoard + CSV loggers
│   ├── point_cloud_loss.py       # pure-PyTorch CD loss (optional train constraint)
│   ├── visualize.py              # point cloud export / plotting
│   └── data_transforms.py        # data augmentation transforms
├── scripts/
│   └── install_extensions.sh     # CUDA extension installer
├── tools/
│   ├── train_<dataset>_<category>_<variant>.sh      # one training script per experiment
│   ├── test_<dataset>_<category>_<variant>[_ddim].sh # evaluation per config per sampler
│   └── smoke_test.sh             # minimal 1-epoch sanity run for new machines
├── docs/
│   ├── data_format.md
│   └── development.md
├── train.py                      # entry point: parses args, launches engine
├── test.py                       # entry point: parses args, launches engine
├── convert_cam_params.py
├── requirements.txt
└── README.md
```

---

## Acknowledgement

This project builds on:
- [PVCNN](https://github.com/mit-han-lab/pvcnn)
- [GenRe](https://github.com/xiumingzhang/GenRe-ShapeHD)
- [PCN](https://github.com/wentaoyuan/pcn)
- [MVP](https://github.com/paul007pl/MVP)
- [PyTorchEMD](https://github.com/daerduoCarey/PyTorchEMD)
