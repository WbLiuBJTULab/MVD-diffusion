"""Generate single-view (SEP x5) test configs and scripts for the K=5
checkpoints (K=5 model with single-view input)."""

VARIANT = 'full_v3_k5'

CHECKPOINTS = {
    'chair': 'output/mvp_chair_full_v3_k5/2026-10-08-18-51-16/latest.pth',
    'car': 'output/mvp_car_full_v3_k5/2026-10-07-10-18-01/latest.pth',
    'table': 'output/mvp_table_full_v3_k5/2026-10-11-00-16-20/latest.pth',
    'lamp': 'output/mvp_lamp_full_v3_k5/2026-10-11-19-22-20/latest.pth',
    'airplane': 'output/mvp_airplane_full_v3_k5/2026-10-12-23-01-47/latest.pth',
}

PROTOCOL_OLD = """  num_input_views: 5        # multi-view protocol: anchor + stride-5 fill views
                            # (step = 26 // K), matches the training view layout"""
PROTOCOL_NEW = """  num_input_views: 1        # SEPx5 over-matched row: 1 real view, SEP cycles it
                            # into all 5 JMTP + 3 MDM slots (table 4-4). KEEP
                            # test bs=8: batch sizes divisible by 5 would be
                            # misread as multi-view input (see generator note)"""

TEST_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} SEP×5 过匹配测试 (K=5 模型 + 单视角输入, SEP 复制×5),
## 采样器: DDIM, 单卡 GPU0
## 在项目根目录运行: bash tools/test_mvp_{cat}_{variant}_sv_ddim.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}
CHECKPOINT="{ckpt}"

CUDA_VISIBLE_DEVICES=0 python test.py \\
    --config configs/mvp_{cat}_{variant}_sv_ddim.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --model $CHECKPOINT \\
    --mode test
"""


def derive(cat):
    base = f'configs/mvp_{cat}_{VARIANT}_ddim.yaml'
    out = f'configs/mvp_{cat}_{VARIANT}_sv_ddim.yaml'
    with open(base, 'r', encoding='utf-8') as f:
        text = f.read()
    assert PROTOCOL_OLD in text, f'protocol anchor missing in {base}'
    text = text.replace(PROTOCOL_OLD, PROTOCOL_NEW, 1)
    text = text.replace(
        '#   test.num_input_views: 5 (multi-view protocol: anchor + step-5 fill)',
        '#   test.num_input_views: 1 (single-view protocol, SEP cycles x5)', 1)
    header = (f'# MVP {cat} - {VARIANT} SEPx5 over-matched test config '
              f'(K=5 model, single-view input).\n')
    text = header + text
    with open(out, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out)

    path = f'tools/test_mvp_{cat}_{VARIANT}_sv_ddim.sh'
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(TEST_TEMPLATE.format(cat=cat, variant=VARIANT,
                                     ckpt=CHECKPOINTS[cat]))
    print('wrote', path)


for cat in CHECKPOINTS:
    derive(cat)
