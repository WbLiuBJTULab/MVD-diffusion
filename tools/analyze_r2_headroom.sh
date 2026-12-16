#! /bin/bash
## R2 分区（主视角不可见、补充视角可见）对比：no_mdm vs pure，
## jmtp1_mdm_v1 作参照；数据来自已有测试输出，无需训练/推理。
## 在项目根目录运行: bash tools/analyze_r2_headroom.sh

DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

python -u tools/eval_occlusion_split.py \
    --config configs/mvp_chair_jmtp1_mdm.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --run output/test/2026-09-05-10-36-51/2026-09-06-09-46-23 --name pure \
    --run output/test/2026-08-31-12-12-09/2026-09-01-12-06-45 --name no_mdm \
    --run output/test/2026-09-07-11-32-49/2026-09-08-10-00-57 --name jmtp1_mdm_v1
