#! /bin/bash
## MVP car jmtp1_mdm_v3 测试, 采样器: DDIM, 多视角协议 (K=3), 单卡 GPU0
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 在项目根目录运行: bash tools/test_mvp_car_jmtp1_mdm_v3_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/mvp_car_jmtp1_mdm_v3/2026-09-22-19-30-45/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_car_jmtp1_mdm_v3_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
