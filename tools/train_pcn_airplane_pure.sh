#! /bin/bash
## PCN airplane pure 模型训练, 单卡 GPU0
## 在项目根目录运行: bash tools/train_pcn_airplane_pure.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/pcn_airplane_pure.yaml \
    --dataroot $DATA_ROOT/PCN \
    --gpu 0 \
    --exp_name pcn_airplane_pure
