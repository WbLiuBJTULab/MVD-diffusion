#! /bin/bash
## mvp_chair_full_cd_v2 测试, 采样器: DDIM, 单卡 GPU0
## 在项目根目录运行: bash tools/test_mvp_chair_full_cd_v2_ddim.sh
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
#CHECKPOINT="output/mvp_chair_full_cd_v2/<时间戳>/latest.pth"
CHECKPOINT="output/mvp_chair_full_cd_v2/2026-08-30-12-06-57/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_chair_full_cd_v2_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
