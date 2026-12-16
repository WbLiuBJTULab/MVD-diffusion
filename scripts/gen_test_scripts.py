"""One-off script: generate test scripts for every config (ddpm + ddim variants)."""
import os

# (script_stem, config_name, dataset_subdir, exp_name, sampler_label)
VARIANTS = []
for base, subdir in [
    ('mvp_chair_full', 'MVP/raw'),
    ('mvp_chair_no_mdm', 'MVP/raw'),
    ('mvp_chair_no_jmtp', 'MVP/raw'),
    ('mvp_chair_pure', 'MVP/raw'),
    ('pcn_chair_full', 'PCN'),
]:
    for suffix, sampler in [('', 'ddpm'), ('_ddim', 'ddim')]:
        VARIANTS.append((base + suffix, subdir, sampler))

TEMPLATE = """#! /bin/bash
## {title} 测试, 采样器: {sampler}, 单卡 GPU0
## 在项目根目录运行: bash tools/test_{stem}.sh
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 可视化模式: 把 --mode test 换成 --mode visualize --save_interval 100

DATA_ROOT=${{MVD_DATA_ROOT:-/data/Dataset}}
CHECKPOINT="output/{exp_name}/<时间戳>/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \\
    --config configs/{config}.yaml \\
    --dataroot $DATA_ROOT/{subdir} \\
    --gpu 0 \\
    --model $CHECKPOINT \\
    --mode test
"""

for stem, subdir, sampler in VARIANTS:
    # The checkpoint comes from the base (DDPM) training run; the sampler only
    # affects inference, so ddim scripts point at the base experiment's output.
    exp_name = stem[:-len('_ddim')] if stem.endswith('_ddim') else stem
    path = os.path.join('tools', f'test_{stem}.sh')
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(TEMPLATE.format(
            title=stem,
            sampler=sampler.upper(),
            stem=stem,
            exp_name=exp_name,
            config=stem,
            subdir=subdir,
        ))
    print('wrote', path)
