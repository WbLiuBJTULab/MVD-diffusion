#! /bin/bash
## MVP chair 消融: 关闭 MDM (保留 JMTP), 单卡 GPU0
## 在项目根目录运行: bash tools/train_mvp_chair_no_mdm.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/mvp_chair_no_mdm.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --exp_name mvp_chair_no_mdm
