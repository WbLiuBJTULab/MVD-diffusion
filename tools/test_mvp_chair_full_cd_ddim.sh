#! /bin/bash
## mvp_chair_full_cd 测试, 采样器: DDIM, 单卡 GPU0
## 在项目根目录运行: bash tools/test_mvp_chair_full_cd_ddim.sh
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
#CHECKPOINT="output/mvp_chair_full_cd/<时间戳>/latest.pth"
CHECKPOINT="output/mvp_chair_full_cd/2026-08-29-13-35-07/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_chair_full_cd_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
