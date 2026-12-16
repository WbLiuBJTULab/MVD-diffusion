#! /bin/bash
## PCN airplane pure 测试, 采样器: DDIM, 单视角协议 (PCN 测试集每模型仅
## 1 个 partial 视角), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_pcn_airplane_pure_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/pcn_airplane_pure/2026-10-05-09-30-56/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/pcn_airplane_pure_ddim.yaml \
    --dataroot $DATA_ROOT/PCN \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
