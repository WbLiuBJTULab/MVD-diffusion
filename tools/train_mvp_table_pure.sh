#! /bin/bash
## MVP table pure 模型训练 (JMTP1 无 MDM 归因基线), 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_table_pure.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_table_pure.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_table_pure
