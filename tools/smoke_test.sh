#! /bin/bash
## 冒烟测试: 1 个 epoch, bs=2, 用于部署后快速验证环境/数据/前向是否正常
## 在项目根目录运行: bash tools/smoke_test.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python train.py \
    --dataset mvp \
    --category chair \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --bs 2 \
    --niter 1 \
    --exp_name smoke_test
