"""Generate PCN full_v3 train/test configs and scripts (airplane, car, lamp)."""

CATEGORIES = ['airplane', 'car', 'lamp']

MV_BLOCK = """  num_input_views: 3        # multi-view protocol: anchor -> JMTP slot, anchor +
                            # 8j fill views; matches the training view layout"""
SV_BLOCK = """  num_input_views: 1        # PCN test provides ONE partial view per model:
                            # single-view protocol, SEP cycles it into the 3
                            # condition slots (matches the PCN literature)"""

TRAIN_TEMPLATE = """#! /bin/bash
## PCN {cat} full_v3 模型训练, 单卡 GPU0
## 在项目根目录运行: bash tools/train_pcn_{cat}_full_v3.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}

CUDA_VISIBLE_DEVICES=0 python train.py \\
    --config configs/pcn_{cat}_full_v3.yaml \\
    --dataroot $DATA_ROOT/PCN \\
    --gpu 0 \\
    --exp_name pcn_{cat}_full_v3
"""

TEST_TEMPLATE = """#! /bin/bash
## PCN {cat} full_v3 测试, 采样器: DDIM, 单视角协议 (PCN 测试集每模型仅 1 视角), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_pcn_{cat}_full_v3_ddim.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}
CHECKPOINT="output/pcn_{cat}_full_v3/<时间戳>/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \\
    --config configs/pcn_{cat}_full_v3_ddim.yaml \\
    --dataroot $DATA_ROOT/PCN \\
    --gpu 0 \\
    --model $CHECKPOINT \\
    --mode test
"""


def derive(base_path, cat, out_path, drop_mv):
    with open(base_path, 'r', encoding='utf-8') as f:
        text = f.read()
    assert 'dataset: mvp' in text, f'dataset anchor missing in {base_path}'
    assert 'category: chair' in text, f'category anchor missing in {base_path}'
    text = text.replace('dataset: mvp', 'dataset: pcn', 1)
    text = text.replace('category: chair', f'category: {cat}', 1)
    if drop_mv:
        assert MV_BLOCK in text, f'num_input_views block missing in {base_path}'
        text = text.replace(MV_BLOCK, SV_BLOCK, 1)
    header = (f'# PCN {cat} - full_v3 (dataset port of mvp_chair_full_v3; '
              f'only dataset/category differ'
              + (', plus single-view test protocol' if drop_mv else '')
              + ').\n')
    text = header + text
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out_path)


for cat in CATEGORIES:
    derive('configs/mvp_chair_full_v3.yaml', cat,
           f'configs/pcn_{cat}_full_v3.yaml', drop_mv=False)
    derive('configs/mvp_chair_full_v3_ddim.yaml', cat,
           f'configs/pcn_{cat}_full_v3_ddim.yaml', drop_mv=True)
    for template, path in [
        (TRAIN_TEMPLATE, f'tools/train_pcn_{cat}_full_v3.sh'),
        (TEST_TEMPLATE, f'tools/test_pcn_{cat}_full_v3_ddim.sh'),
    ]:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(template.format(cat=cat))
        print('wrote', path)
