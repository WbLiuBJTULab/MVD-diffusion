"""Generate full-model train/test configs and scripts for the MVP
category-extension runs (airplane, car, table)."""
import os

CATEGORIES = ['airplane', 'car', 'table']

TRAIN_TEMPLATE = """#! /bin/bash
## MVP {cat} full 模型训练, 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_{cat}_full.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}

CUDA_VISIBLE_DEVICES=0 python train.py \\
    --config configs/mvp_{cat}_full.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --exp_name mvp_{cat}_full
"""

TEST_TEMPLATE = """#! /bin/bash
## MVP {cat} full 测试, 采样器: DDIM, 多视角协议 (K=3), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_mvp_{cat}_full_ddim.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}
CHECKPOINT="output/mvp_{cat}_full/<时间戳>/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \\
    --config configs/mvp_{cat}_full_ddim.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --model $CHECKPOINT \\
    --mode test
"""


def derive(base_path, cat, out_path):
    with open(base_path, 'r', encoding='utf-8') as f:
        text = f.read()
    assert 'category: chair' in text, f'category anchor missing in {base_path}'
    text = text.replace('category: chair', f'category: {cat}', 1)
    header = (f'# MVP {cat} - full model (category extension of '
              f'mvp_chair_full; only the category differs).\n')
    text = header + text
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out_path)


for cat in CATEGORIES:
    derive('configs/mvp_chair_full.yaml', cat, f'configs/mvp_{cat}_full.yaml')
    derive('configs/mvp_chair_full_ddim.yaml', cat,
           f'configs/mvp_{cat}_full_ddim.yaml')
    for template, path in [
        (TRAIN_TEMPLATE, f'tools/train_mvp_{cat}_full.sh'),
        (TEST_TEMPLATE, f'tools/test_mvp_{cat}_full_ddim.sh'),
    ]:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(template.format(cat=cat))
        print('wrote', path)
