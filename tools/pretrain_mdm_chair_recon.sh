#! /bin/bash
## MDM 独立预训练：跨视角重建目标（MVP chair），单卡 GPU0
## 在项目根目录运行: bash tools/pretrain_mdm_chair_recon.sh
## 预训练完成后，把 output/mdm_pretrain/<时间戳>/mdm_pretrained.pth 填入
## configs/mvp_chair_no_jmtp_recon.yaml 的 mdm.pretrained

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

CUDA_VISIBLE_DEVICES=0 python tools/pretrain_mdm.py \
    --config configs/mvp_chair_no_jmtp_recon.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    2>&1 | tee pretrain_mdm_$(date +%Y-%m-%d-%H-%M-%S).log
