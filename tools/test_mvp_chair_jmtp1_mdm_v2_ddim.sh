#! /bin/bash
## mvp_chair_jmtp1_mdm_v2 测试, 采样器: DDIM, 多视角协议 (K=3), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径
## 在项目根目录运行: bash tools/test_mvp_chair_jmtp1_mdm_v2_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/mvp_chair_jmtp1_mdm_v2/2026-09-08-17-33-34/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_chair_jmtp1_mdm_v2_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
