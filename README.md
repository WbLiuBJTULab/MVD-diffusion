# A Multi-View Dependency Diffusion Model for Point Cloud Completion

Implementation of **MVD-diffusion**, a diffusion-based point cloud completion method that learns multi-view dependency representations and supports both multi-view and single-view completion.

## Overview

MVD-diffusion uses a pretrained Multi-view Dependency Model (MDM) to encode shared geometry across views, injects multi-view observations into the denoising process through a Joint Multi-view Transition Probability (JMTP) constraint, and adapts the multi-view model to single-view input with a Single-view Enhancement Process (SEP).

## Repository Structure

```text
MVD-diffusion/
├── configs/                  # experiment and ablation configuration files
├── datasets/                 # PCN / MVP dataset loaders
├── model/                    # diffusion pipeline, backbones, MDM and heads
├── modules/                  # PVCNN / PointNet building blocks
├── engine/                   # training and evaluation loops
├── metrics/                  # CD / EMD / F-score evaluation
├── tools/                    # training and testing scripts
├── visualization/            # plotting and qualitative visualization scripts
├── results/                  # released evaluation outputs for comparison experiments
├── docs/                     # data format and development notes
├── train.py, test.py         # entry points
├── convert_cam_params.py     # GenRe camera-parameter preprocessing
└── requirements.txt
```

## Released Results

The evaluation outputs of the main comparison experiments are provided under `results/`, following the test-output layout of this project:

```text
results/test/<training_timestamp>/<test_timestamp>/
```

Each directory contains the run configuration, evaluation log, metric summary and evaluation script. See [results/README.md](results/README.md) for the experiment list, metric summary and available checkpoints.

Model checkpoints are available on the [Releases](../../releases) page.

## Requirements

Recommended environment: **Ubuntu 22.04 LTS**, **Python 3.10**, **CUDA 12.1**, PyTorch 2.1.

```bash
# Install PyTorch first (example)
conda create -n mvd python=3.10
conda activate mvd
conda install pytorch==2.1.2 torchvision==0.16.2 pytorch-cuda=12.1 -c pytorch -c nvidia

# Install dependencies and CUDA extensions
pip install ninja
pip install -r requirements.txt
bash scripts/install_extensions.sh
```

`requirements.txt` intentionally does not pin torch; see the comments in the file when using a prebuilt PyTorch image.

## Data

| Dataset | Layout | Views |
|---|---|---|
| PCN (`.ply`) | `{split}.list`, `{split}/partial/{cat}/{model}_{0..7}.ply`, `{split}/complete/{cat}/{model}.ply` | 8 train / 1 test |
| MVP (`.h5`) | `mvp_train_input.h5`, `mvp_train_gt_{npoints}pts.h5`, `mvp_test_input.h5`, `mvp_test_gt_{npoints}pts.h5` | 26 train / 1 test |

The dataset root can be set with `--dataroot` or the `MVD_DATA_ROOT` environment variable. See [docs/data_format.md](docs/data_format.md) for details, and use `convert_cam_params.py` for GenRe-style rendered data.

## Training

```bash
# MVP
python train.py --dataset mvp --category chair --dataroot /path/to/mvp

# PCN
python train.py --dataset pcn --category chair --dataroot /path/to/pcn
```

One-click training scripts are available under `tools/`:

```bash
bash tools/train_mvp_chair_full.sh
bash tools/train_mvp_chair_no_mdm.sh
bash tools/train_mvp_chair_pure.sh
bash tools/train_pcn_chair_full.sh
```

The exact configurations of the released comparison runs are provided in their directories under `results/`.

## Testing

```bash
python test.py --dataset mvp --category chair --dataroot /path/to/mvp \
    --model /path/to/checkpoint.pth --mode test
```

The released evaluation outputs can be inspected under `results/`, and the corresponding checkpoints are available from Releases. See [results/README.md](results/README.md) for run-specific configuration and checkpoint mapping.

## License and Acknowledgements

This project is released under the MIT License; see [LICENSE](LICENSE).

It builds on the following open-source projects:
- [PVCNN](https://github.com/mit-han-lab/pvcnn)
- [GenRe](https://github.com/xiumingzhang/GenRe-ShapeHD)
- [PCN](https://github.com/wentaoyuan/pcn)
- [MVP](https://github.com/paul007pl/MVP)
- [PyTorchEMD](https://github.com/daerduoCarey/PyTorchEMD)

