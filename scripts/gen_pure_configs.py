"""Generate pure (JMTP1, no MDM) train/test configs and scripts for MVP
car/airplane/table/lamp."""

CATEGORIES = ['car', 'airplane', 'table', 'lamp']
VARIANT = 'pure'

TRAIN_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 模型训练 (JMTP1 无 MDM 归因基线), 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_{cat}_{variant}.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}

CUDA_VISIBLE_DEVICES=0 python train.py \\
    --config configs/mvp_{cat}_{variant}.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --exp_name mvp_{cat}_{variant}
"""

TEST_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 测试, 采样器: DDIM, 单视角协议 (3900 样本, 与
## jmtp1_mdm_v3 的 K=3 协议同锚点同 GT, 可直接对比), 单卡 GPU0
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


def derive(base_path, cat, out_path):
    with open(base_path, 'r', encoding='utf-8') as f:
        text = f.read()
    assert 'category: chair' in text, f'category anchor missing in {base_path}'
    text = text.replace('category: chair', f'category: {cat}', 1)
    header = (f'# MVP {cat} - {VARIANT} (category extension of '
              f'mvp_chair_{VARIANT}; only the category differs).\n')
    text = header + text
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out_path)


for cat in CATEGORIES:
    derive(f'configs/mvp_chair_{VARIANT}.yaml', cat,
           f'configs/mvp_{cat}_{VARIANT}.yaml')
    derive(f'configs/mvp_chair_{VARIANT}_ddim.yaml', cat,
           f'configs/mvp_{cat}_{VARIANT}_ddim.yaml')
    for template, path in [
        (TRAIN_TEMPLATE, f'tools/train_mvp_{cat}_{VARIANT}.sh'),
        (TEST_TEMPLATE, f'tools/test_mvp_{cat}_{VARIANT}_ddim.sh'),
    ]:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(template.format(cat=cat, variant=VARIANT))
        print('wrote', path)
