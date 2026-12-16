#! /bin/bash
## 分区对比：任意测试 run 与 pure 基线的遮挡三区对比（R1 主视角可见 /
## R2 仅补充视角可见 / R3 全不可见）；配对差 = <显示名> - pure。
## 用法: bash tools/analyze_occlusion_vs_pure.sh <测试输出目录> <显示名>

set -e
RUN_DIR=${1:?usage: bash tools/analyze_occlusion_vs_pure.sh <test_output_dir> <name>}
NAME=${2:?usage: bash tools/analyze_occlusion_vs_pure.sh <test_output_dir> <name>}
DATA_ROOT=${MVD_DATA_ROOT:-/data/Dataset}

python -u tools/eval_occlusion_split.py \
    --config configs/mvp_chair_jmtp1_mdm.yaml \
    --dataroot $DATA_ROOT/MVP/raw \
    --run output/test/2026-09-05-10-36-51/2026-09-06-09-46-23 --name pure \
    --run "$RUN_DIR" --name "$NAME" \
    --run output/test/2026-09-07-11-32-49/2026-09-08-10-00-57 --name jmtp1_mdm_v1
