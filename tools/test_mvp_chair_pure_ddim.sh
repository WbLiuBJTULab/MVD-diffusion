#! /bin/bash
## mvp_chair_pure_ddim 测试, 采样器: DDIM, 单卡 GPU0
## 在项目根目录运行: bash tools/test_mvp_chair_pure_ddim.sh
## 使用前把 CHECKPOINT 改成实际的 checkpoint 路径 (resume 可用 latest.pth)
## 可视化模式: 把 --mode test 换成 --mode visualize --save_interval 100

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}
#CHECKPOINT="output/mvp_chair_pure/<时间戳>/latest.pth"
CHECKPOINT="output/mvp_chair_pure/2026-09-05-10-36-51/latest.pth"

CUDA_VISIBLE_DEVICES=0 python test.py \
    --config configs/mvp_chair_pure_ddim.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --gpu 0 \
    --model $CHECKPOINT \
    --mode test
