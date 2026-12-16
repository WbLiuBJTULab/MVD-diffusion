#! /bin/bash
## MVP chair full_v3_k5 测试 (SEP x5, K=5 模型 + 单视角输入), 采样器: DDIM, 单卡 GPU0
## 在项目根目录运行: bash tools/test_mvp_chair_full_v3_k5_sv_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/mvp_chair_full_v3_k5/2026-10-08-18-51-16/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_chair_full_v3_k5_sv_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
