"""Generate PCN pure (JMTP1, no MDM) train/test configs and scripts for
airplane/car/lamp."""

CATEGORIES = ['airplane', 'car', 'lamp']
VARIANT = 'pure'

NUM_VIEWS_OLD = '  num_views: 3              # JMTP condition: 3 views (same as full / no_mdm)'
NUM_VIEWS_NEW = '  num_views: 1              # pure baseline (PVD*): single-view condition only'

TRAIN_TEMPLATE = """#! /bin/bash
## PCN {cat} {variant} 模型训练 (JMTP1 无 MDM, 新工程 PVD* 基线, 表 4-1 PVD* 行), 单卡 GPU0
## 在项目根目录运行: bash tools/train_pcn_{cat}_{variant}.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}

CUDA_VISIBLE_DEVICES=0 python train.py \\
    --config configs/pcn_{cat}_{variant}.yaml \\
    --dataroot $DATA_ROOT/PCN \\
    --gpu 0 \\
    --exp_name pcn_{cat}_{variant}
"""

TEST_TEMPLATE = """#! /bin/bash
## PCN {cat} {variant} 测试, 采样器: DDIM, 单视角协议 (PCN 测试集每模型仅
## 1 个 partial 视角), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_pcn_{cat}_{variant}_ddim.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}
CHECKPOINT="output/pcn_{cat}_{variant}/<时间戳>/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \\
    --config configs/pcn_{cat}_{variant}_ddim.yaml \\
    --dataroot $DATA_ROOT/PCN \\
    --gpu 0 \\
    --model $CHECKPOINT \\
    --mode test
"""


def derive(base_path, out_path):
    with open(base_path, 'r', encoding='utf-8') as f:
        text = f.read()
    assert NUM_VIEWS_OLD in text, f'num_views anchor missing in {base_path}'
    text = text.replace(NUM_VIEWS_OLD, NUM_VIEWS_NEW, 1)
    header = (f'# PCN {VARIANT} = PVD* baseline (JMTP1 + no MDM, pure MSE; '
              f'user-confirmed definition 2026-10-04).\n')
    text = header + text
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out_path)


for cat in CATEGORIES:
    derive(f'configs/pcn_{cat}_no_mdm.yaml',
           f'configs/pcn_{cat}_{VARIANT}.yaml')
    derive(f'configs/pcn_{cat}_no_mdm_ddim.yaml',
           f'configs/pcn_{cat}_{VARIANT}_ddim.yaml')
    for template, path in [
        (TRAIN_TEMPLATE, f'tools/train_pcn_{cat}_{VARIANT}.sh'),
        (TEST_TEMPLATE, f'tools/test_pcn_{cat}_{VARIANT}_ddim.sh'),
    ]:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(template.format(cat=cat, variant=VARIANT))
        print('wrote', path)
