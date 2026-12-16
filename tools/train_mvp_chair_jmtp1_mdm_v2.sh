#! /bin/bash
## MVP chair jmtp1_mdm_v2 训练 (单视角 JMTP + 预训练 MDM v2, 全程冻结), 单卡 GPU0
## 运行前确认 output/mdm_pretrain/2026-09-08-14-59-34/mdm_pretrained.pth 存在
## 在项目根目录运行: bash tools/train_mvp_chair_jmtp1_mdm_v2.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_chair_jmtp1_mdm_v2.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_chair_jmtp1_mdm_v2
