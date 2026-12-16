#! /bin/bash
## MDM 独立预训练 v3：互补区域重建目标 + 全类别 + 加宽注入通路，单卡 GPU0
## 在项目根目录运行: bash tools/pretrain_mdm_all_complement_v3.sh
## 日志自动保存到 output/mdm_pretrain/<时间戳>/log.txt

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python -u tools/pretrain_mdm.py \
    --config configs/mvp_chair_jmtp1_mdm.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --category all \
    --target complement \
    --latent_multiplier 80 \
    --mdm_multiplier 1.0 \
    --niter 300 --bs 64 --eval_every 20
