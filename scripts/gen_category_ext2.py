"""Generate no_mdm and full_v3 train/test configs and scripts for the
MVP category-extension runs (airplane, car, table)."""
import os

CATEGORIES = ['airplane', 'car', 'table']

STALE_COMMENT = """  num_input_views: 3        # multi-view protocol: 3 evenly-spaced distinct views
                            # per object, one completion per object (150 samples;
                            # NOT comparable with the 3900 single-view protocol)"""
FIXED_COMMENT = """  num_input_views: 3        # multi-view protocol (3900 samples): each sample
                            # keeps its own view as the anchor (slot 0), the
                            # other K-1 slots are filled by the fixed rule
                            # (anchor + 8j) mod 26; same anchors and GT as the
                            # single-view protocol, directly comparable"""

TRAIN_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 模型训练, 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_{cat}_{variant}.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}

CUDA_VISIBLE_DEVICES=0 python train.py \\
    --config configs/mvp_{cat}_{variant}.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --exp_name mvp_{cat}_{variant}
"""

TEST_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 测试, 采样器: DDIM, 多视角协议 (K=3), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_mvp_{cat}_{variant}_ddim.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}
CHECKPOINT="output/mvp_{cat}_{variant}/<时间戳>/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \\
    --config configs/mvp_{cat}_{variant}_ddim.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --model $CHECKPOINT \\
    --mode test
"""


def derive(base_path, cat, variant, out_path):
    with open(base_path, 'r', encoding='utf-8') as f:
        text = f.read()
    assert 'category: chair' in text, f'category anchor missing in {base_path}'
    text = text.replace('category: chair', f'category: {cat}', 1)
    if STALE_COMMENT in text:
        text = text.replace(STALE_COMMENT, FIXED_COMMENT, 1)
    header = (f'# MVP {cat} - {variant} (category extension of '
              f'mvp_chair_{variant}; only the category differs).\n')
    text = header + text
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out_path)


for cat in CATEGORIES:
    for variant in ['no_mdm', 'full_v3']:
        derive(f'configs/mvp_chair_{variant}.yaml', cat, variant,
               f'configs/mvp_{cat}_{variant}.yaml')
        derive(f'configs/mvp_chair_{variant}_ddim.yaml', cat, variant,
               f'configs/mvp_{cat}_{variant}_ddim.yaml')
        for template, path in [
            (TRAIN_TEMPLATE, f'tools/train_mvp_{cat}_{variant}.sh'),
            (TEST_TEMPLATE, f'tools/test_mvp_{cat}_{variant}_ddim.sh'),
        ]:
            with open(path, 'w', encoding='utf-8', newline='') as f:
                f.write(template.format(cat=cat, variant=variant))
            print('wrote', path)
