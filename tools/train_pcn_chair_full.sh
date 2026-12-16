#! /bin/bash
## PCN chair 完整模型 (MDM+JMTP), 单卡 GPU0
## 需要 open3d 系统依赖: apt-get install -y libx11-6 libgl1 libglib2.0-0
## 在项目根目录运行: bash tools/train_pcn_chair_full.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --config configs/pcn_chair_full.yaml \
    --dataroot $DATA_ROOT/PCN \
    --gpu 0 \
    --exp_name pcn_chair_full
