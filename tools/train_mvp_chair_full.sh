#! /bin/bash
## MVP chair 完整模型 (MDM+JMTP), 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_chair_full.sh
## 多卡 DDP: CUDA_VISIBLE_DEVICES=0,1,2,3 并将 --gpu 0 换成 --distributed multi

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_chair_full.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_chair_full
