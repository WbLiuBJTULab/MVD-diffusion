#! /bin/bash
## MVP chair 完整模型 + CD 结果约束, 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_chair_full_cd.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_chair_full_cd.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_chair_full_cd
