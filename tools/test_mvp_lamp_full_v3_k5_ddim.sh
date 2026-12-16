#! /bin/bash
## MVP lamp full_v3_k5 测试, 采样器: DDIM, 多视角协议 K=5 (step=5 补齐), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_mvp_lamp_full_v3_k5_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/mvp_lamp_full_v3_k5/2026-10-11-19-22-20/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_lamp_full_v3_k5_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
