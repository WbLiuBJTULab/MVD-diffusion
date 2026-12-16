#! /bin/bash
## MVP chair no_jmtp_recon2 训练 (加载预训练 MDM), 单卡 GPU0
## 前提: configs/mvp_chair_no_jmtp_recon.yaml 里已填 mdm.pretrained
## 在项目根目录运行: bash tools/train_mvp_chair_no_jmtp_recon2.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_chair_no_jmtp_recon.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_chair_no_jmtp_recon2
