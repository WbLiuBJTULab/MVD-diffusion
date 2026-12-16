#! /bin/bash
## MVP table full 模型训练, 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_table_full.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_table_full.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_table_full
