#! /bin/bash
## MVP airplane full_v3_k5 模型训练 (K=5 视角档: JMTP5 + 冻结 v3 MDM3), 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_airplane_full_v3_k5.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_airplane_full_v3_k5.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_airplane_full_v3_k5
