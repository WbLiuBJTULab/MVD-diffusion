#! /bin/bash
## 消融实验队列：依次训练各组，每组训完自动用 DDIM 跑完整测试。
## 单卡串行；某组失败不中断后续组（日志里可查）。
## 用法: nohup bash tools/run_ablation_queue.sh > ablation_queue.log 2>&1 &
## 进度: tail -f ablation_queue.log

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

EXPERIMENTS=(
    "mvp_chair_pure"            # 核心消融：无 MDM 无 JMTP
    "mvp_chair_no_mdm"          # 核心消融：仅 JMTP
    "mvp_chair_no_jmtp"         # 核心消融：仅 MDM
    "mvp_chair_full_cd_v2"      # 探索项：CD 约束 v2 (weight 0.05 + union + warmup)
)

for exp in "${EXPERIMENTS[@]}"; do
    echo "===== [$(date '+%F %T')] TRAIN $exp ====="
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --config configs/$exp.yaml \
        --dataroot $DATA_ROOT/MVP/raw \
        --gpu 0 \
        --exp_name $exp

    CKPT=$(ls -t output/$exp/*/latest.pth 2>/dev/null | head -1)
    if [ -z "$CKPT" ]; then
        echo "===== [$(date '+%F %T')] SKIP TEST $exp: no checkpoint found ====="
        continue
    fi

    echo "===== [$(date '+%F %T')] TEST $exp ($CKPT) ====="
    CUDA_VISIBLE_DEVICES=0 python test.py \
        --config configs/${exp}_ddim.yaml \
        --dataroot $DATA_ROOT/MVP/raw \
        --gpu 0 \
        --model $CKPT \
        --mode test
done

echo "===== [$(date '+%F %T')] ALL DONE ====="
