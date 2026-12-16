#! /bin/bash
## MVP table no_mdm 测试, 采样器: DDIM, 单视角协议 (SEP x3), 单卡 GPU0
## 在项目根目录运行: bash tools/test_mvp_table_no_mdm_sv_ddim.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
CHECKPOINT="output/mvp_table_no_mdm/2026-09-13-07-48-24/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_table_no_mdm_sv_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
