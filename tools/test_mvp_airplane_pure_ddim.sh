#! /bin/bash
## MVP airplane pure 测试, 采样器: DDIM, 单视角协议, 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_mvp_airplane_pure_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/mvp_airplane_pure/2026-09-29-17-19-48/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_airplane_pure_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
