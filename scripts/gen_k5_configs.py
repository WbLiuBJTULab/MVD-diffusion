"""Generate K=5 view-tier configs and scripts for all 5 MVP categories."""

CATEGORIES = ['chair', 'car', 'airplane', 'table', 'lamp']
VARIANT = 'full_v3_k5'

NUM_VIEWS_OLD = '  num_views: 3              # JMTP condition: 3 views (same as full / no_mdm)'
NUM_VIEWS_NEW = '  num_views: 5              # K=5 tier: JMTP condition on 5 views; MDM still 3'

DDIM_HEADER_OLD = '#   test.num_input_views: 3 (multi-view protocol: anchor + step-8 fill)'
DDIM_HEADER_NEW = '#   test.num_input_views: 5 (multi-view protocol: anchor + step-5 fill)'

PROTOCOL_OLD = """  num_input_views: 3        # multi-view protocol: anchor -> JMTP slot, anchor +
                            # 8j fill views; matches the training view layout"""
PROTOCOL_NEW = """  num_input_views: 5        # multi-view protocol: anchor + stride-5 fill views
                            # (step = 26 // K), matches the training view layout"""

TRAIN_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 模型训练 (K=5 视角档: JMTP5 + 冻结 v3 MDM3), 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_{cat}_{variant}.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}

CUDA_VISIBLE_DEVICES=0 python train.py \\
    --config configs/mvp_{cat}_{variant}.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --exp_name mvp_{cat}_{variant}
"""

TEST_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 测试, 采样器: DDIM, 多视角协议 K=5 (step=5 补齐), 单卡 GPU0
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


def derive(base_path, out_path):
    with open(base_path, 'r', encoding='utf-8') as f:
        text = f.read()
    assert NUM_VIEWS_OLD in text, f'num_views anchor missing in {base_path}'
    text = text.replace(NUM_VIEWS_OLD, NUM_VIEWS_NEW, 1)
    if DDIM_HEADER_OLD in text:
        text = text.replace(DDIM_HEADER_OLD, DDIM_HEADER_NEW, 1)
    if PROTOCOL_OLD in text:
        text = text.replace(PROTOCOL_OLD, PROTOCOL_NEW, 1)
    header = (f'# MVP {VARIANT} (K=5 view tier of full_v3; JMTP 3->5 views, '
              f'MDM unchanged/frozen).\n')
    text = header + text
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out_path)


for cat in CATEGORIES:
    derive(f'configs/mvp_{cat}_full_v3.yaml',
           f'configs/mvp_{cat}_{VARIANT}.yaml')
    derive(f'configs/mvp_{cat}_full_v3_ddim.yaml',
           f'configs/mvp_{cat}_{VARIANT}_ddim.yaml')
    for template, path in [
        (TRAIN_TEMPLATE, f'tools/train_mvp_{cat}_{VARIANT}.sh'),
        (TEST_TEMPLATE, f'tools/test_mvp_{cat}_{VARIANT}_ddim.sh'),
    ]:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(template.format(cat=cat, variant=VARIANT))
        print('wrote', path)
