"""Generate PCN no_mdm (JMTP3, no MDM) train/test configs and scripts for
airplane/car/lamp."""

CATEGORIES = ['airplane', 'car', 'lamp']
VARIANT = 'no_mdm'

MDM_BLOCK_OLD = """  enabled: true             # set to false to disable MDM"""
MDM_BLOCK_NEW = """  enabled: false            # ablation: MDM disabled (JMTP3 only)"""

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

TRAIN_TEMPLATE = """#! /bin/bash
## PCN {cat} {variant} 模型训练 (JMTP3 无 MDM, 表 4-1 参考行), 单卡 GPU0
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
    assert MDM_BLOCK_OLD in text, f'mdm.enabled anchor missing in {base_path}'
    for block in PRETRAIN_BLOCKS:
        if block in text:
            text = text.replace(block, '', 1)
            break
    else:
        raise AssertionError(f'pretrained block missing in {base_path}')
    text = text.replace(MDM_BLOCK_OLD, MDM_BLOCK_NEW, 1)
    text = text.replace(MDM_INPUT_BLOCK, '', 1)
    header = (f'# PCN {VARIANT} (no-MDM ablation of the full_v3 config; '
              f'only the MDM toggles differ).\n')
    text = header + text
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out_path)


for cat in CATEGORIES:
    derive(f'configs/pcn_{cat}_full_v3.yaml',
           f'configs/pcn_{cat}_{VARIANT}.yaml')
    derive(f'configs/pcn_{cat}_full_v3_ddim.yaml',
           f'configs/pcn_{cat}_{VARIANT}_ddim.yaml')
    for template, path in [
        (TRAIN_TEMPLATE, f'tools/train_pcn_{cat}_{VARIANT}.sh'),
        (TEST_TEMPLATE, f'tools/test_pcn_{cat}_{VARIANT}_ddim.sh'),
    ]:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(template.format(cat=cat, variant=VARIANT))
        print('wrote', path)
