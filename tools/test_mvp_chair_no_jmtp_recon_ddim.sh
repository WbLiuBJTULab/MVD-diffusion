#! /bin/bash
## mvp_chair_no_jmtp_recon 测试, 采样器: DDIM, 多视角协议, 单卡 GPU0
## 在项目根目录运行: bash tools/test_mvp_chair_no_jmtp_recon_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/mvp_chair_no_jmtp_recon/2026-09-04-11-05-11/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_chair_no_jmtp_recon_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
