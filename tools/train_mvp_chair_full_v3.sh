#! /bin/bash
## MVP chair full_v3 训练 (JMTP3 + 冻结 v3 MDM), 单卡 GPU0
## 运行前确认 output/mdm_pretrain/2026-09-09-14-25-38/mdm_pretrained.pth 存在
## 在项目根目录运行: bash tools/train_mvp_chair_full_v3.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_chair_full_v3.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_chair_full_v3
