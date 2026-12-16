#! /bin/bash
## pcn_chair_full_ddim 测试, 采样器: DDIM, 单卡 GPU0
## 在项目根目录运行: bash tools/test_pcn_chair_full_ddim.sh
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 可视化模式: 把 --mode test 换成 --mode visualize --save_interval 100

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/pcn_chair_full/<时间戳>/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/pcn_chair_full_ddim.yaml \
    --dataroot $DATA_ROOT/PCN \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
