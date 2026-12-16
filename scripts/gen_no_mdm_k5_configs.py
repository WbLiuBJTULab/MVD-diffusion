"""Generate no_mdm K=5 (JMTP5, no MDM) configs and scripts for all 5 MVP
categories."""

CATEGORIES = ['chair', 'car', 'airplane', 'table', 'lamp']
VARIANT = 'no_mdm_k5'

MDM_BLOCK_OLD = '  enabled: true             # set to false to disable MDM'
MDM_BLOCK_NEW = '  enabled: false            # ablation: MDM disabled (JMTP5 only)'

PRETRAIN_BLOCKS = ["""  pretrained: output/mdm_pretrain/2026-09-09-14-25-38/mdm_pretrained.pth
                            # v3 bandwidth-pack pretrained MDM (cross-category,
                            # complement target; dependency increment +8.4% at
                            # the selected eval@220 checkpoint, README #22)
  freeze_epochs: 1000       # = niter: keep MDM frozen for the WHOLE run so the
                            # pretrained dependency structure survives joint
                            # training; only backbone/head/recon-head adapt.
                            # Also prevents the JMTP3 condition-redundancy
                            # posterior collapse seen in the old full (#9).

""", """  pretrained: output/mdm_pretrain/2026-09-09-14-25-38/mdm_pretrained.pth
                            # v3 bandwidth-pack pretrained MDM (cross-category,
                            # complement target; dependency increment +8.4% at
                            # the selected eval@220 checkpoint, README #22)
  freeze_epochs: 1000       # = niter: MDM frozen for the whole run

"""]

MDM_INPUT_BLOCK = """  mdm_input: views          # REQUIRED: JMTP mode defaults MDM slots to noise
                            # (legacy); this model needs the real views.
"""

PROTOCOL_OLD = """  num_input_views: 5        # multi-view protocol: anchor + stride-5 fill views
                            # (step = 26 // K), matches the training view layout"""
PROTOCOL_SV = """  num_input_views: 1        # SEPx5 over-matched row: 1 real view, SEP cycles it
                            # into all 5 JMTP slots (table 4-4). KEEP test bs=8:
                            # batch sizes divisible by 5 would be misread as
                            # multi-view input (see gen_k5_sv_test_configs.py)"""

TRAIN_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 模型训练 (K=5 视角档, JMTP5 无 MDM), 单卡 GPU0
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

TEST_SV_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} SEP×5 过匹配测试 (K=5 模型 + 单视角输入, SEP 复制×5),
## 采样器: DDIM, 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_mvp_{cat}_{variant}_sv_ddim.sh

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}
CHECKPOINT="output/mvp_{cat}_{variant}/<时间戳>/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \\
    --config configs/mvp_{cat}_{variant}_sv_ddim.yaml \\
    --dataroot $DATA_ROOT/MVP/raw \\
    --gpu 0 \\
    --model $CHECKPOINT \\
    --mode test
"""


def strip_mdm(base_path):
    with open(base_path, 'r', encoding='utf-8') as f:
        text = f.read()
    assert MDM_BLOCK_OLD in text, f'mdm.enabled anchor missing in {base_path}'
    for block in PRETRAIN_BLOCKS:
        if block in text:
            text = text.replace(block, '', 1)
            break
    else:
        raise AssertionError(f'pretrained block missing in {base_path}')
    text = text.replace(MDM_BLOCK_OLD, MDM_BLOCK_NEW, 1)
    text = text.replace(MDM_INPUT_BLOCK, '', 1)
    return text


def write(path, text, header):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(header + text)
    print('wrote', path)


for cat in CATEGORIES:
    write(f'configs/mvp_{cat}_{VARIANT}.yaml',
          strip_mdm(f'configs/mvp_{cat}_full_v3_k5.yaml'),
          f'# MVP {cat} - {VARIANT} (K=5 tier, JMTP5 + no MDM; only the MDM'
          f' toggles differ from full_v3_k5).\n')

    ddim = strip_mdm(f'configs/mvp_{cat}_full_v3_k5_ddim.yaml')
    write(f'configs/mvp_{cat}_{VARIANT}_ddim.yaml', ddim,
          f'# MVP {cat} - {VARIANT} test config (multi-view protocol K=5).\n')

    assert PROTOCOL_OLD in ddim, f'protocol anchor missing for {cat}'
    sv = ddim.replace(PROTOCOL_OLD, PROTOCOL_SV, 1)
    sv = sv.replace(
        '#   test.num_input_views: 5 (multi-view protocol: anchor + step-5 fill)',
        '#   test.num_input_views: 1 (single-view protocol, SEP cycles x5)', 1)
    write(f'configs/mvp_{cat}_{VARIANT}_sv_ddim.yaml', sv,
          f'# MVP {cat} - {VARIANT} SEPx5 over-matched test config '
          f'(K=5 model, single-view input, no MDM).\n')

    for template, path in [
        (TRAIN_TEMPLATE, f'tools/train_mvp_{cat}_{VARIANT}.sh'),
        (TEST_TEMPLATE, f'tools/test_mvp_{cat}_{VARIANT}_ddim.sh'),
        (TEST_SV_TEMPLATE, f'tools/test_mvp_{cat}_{VARIANT}_sv_ddim.sh'),
    ]:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(template.format(cat=cat, variant=VARIANT))
        print('wrote', path)
