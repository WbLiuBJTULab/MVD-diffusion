"""Generate single-view (SEP x3) test configs and scripts for the MDM
value-domain check."""
import re

# (config base name, checkpoint path)
FULL_V3 = {
    'chair':    'output/mvp_chair_full_v3/2026-09-10-11-58-36/latest.pth',
    'car':      'output/mvp_car_full_v3/2026-09-14-11-25-48/latest.pth',
    'airplane': 'output/mvp_airplane_full_v3/2026-09-17-15-46-59/latest.pth',
    'lamp':     'output/mvp_lamp_full_v3/2026-09-16-21-06-34/latest.pth',
}
NO_MDM = {
    'car':      'output/mvp_car_no_mdm/2026-09-12-09-31-28/latest.pth',
    'airplane': 'output/mvp_airplane_no_mdm/2026-09-11-11-09-21/latest.pth',
    'lamp':     'output/mvp_lamp_no_mdm/2026-09-16-02-09-40/latest.pth',
}

# The num_input_views: 3 line plus its indented comment continuation lines.
MV_RE = re.compile(r'  num_input_views: 3[^\n]*\n(?: +#[^\n]*\n)*')
SV_LINE = ('  num_input_views: 1        # single-view protocol: SEP cycles the\n'
           '                            # anchor view into the 3 condition slots\n')

TEST_TEMPLATE = """#! /bin/bash
## MVP {cat} {variant} 测试, 采样器: DDIM, 单视角协议 (SEP x3), 单卡 GPU0
## 与 K=3 多视角协议同锚点同 GT, 可直接对比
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


def derive(cat, variant, ckpt):
    base = f'configs/mvp_{cat}_{variant}_ddim.yaml'
    with open(base, 'r', encoding='utf-8') as f:
        text = f.read()
    assert MV_RE.search(text), f'num_input_views block not found in {base}'
    text = MV_RE.sub(SV_LINE, text, count=1)
    out = f'configs/mvp_{cat}_{variant}_sv_ddim.yaml'
    with open(out, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    print('wrote', out)
    path = f'tools/test_mvp_{cat}_{variant}_sv_ddim.sh'
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(TEST_TEMPLATE.format(cat=cat, variant=variant, ckpt=ckpt))
    print('wrote', path)


for cat, ckpt in FULL_V3.items():
    derive(cat, 'full_v3', ckpt)
for cat, ckpt in NO_MDM.items():
    derive(cat, 'no_mdm', ckpt)
