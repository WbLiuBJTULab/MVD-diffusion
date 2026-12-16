#! /bin/bash
## 环境检查脚本: 收集 GPU / CUDA / 编译工具链 / Python 包 / CUDA 扩展 / 数据集 状态
## 输出一份 txt 报告, 可发给他人诊断环境问题
##
## 用法 (宿主机或容器内均可, 在项目根目录运行):
##   bash scripts/check_env.sh
## 报告生成在项目根目录: env_check_<主机名>_<时间戳>.txt

# 不要在出错时退出 -- 检查脚本要尽可能收集信息
set +e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

REPORT="env_check_$(hostname)_$(date +%Y%m%d_%H%M%S).txt"

# 优先 python, 其次 python3 (服务器上常只有 python3)
if command -v python >/dev/null 2>&1; then
    PY=python
elif command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    PY=""
fi

section() {
    echo "" >> "$REPORT"
    echo "============================================================" >> "$REPORT"
    echo "## $1" >> "$REPORT"
    echo "============================================================" >> "$REPORT"
}

run() {
    # 运行命令并记录输出; 命令不存在时明确标注
    local desc="$1"; shift
    echo "--- $desc" >> "$REPORT"
    echo "\$ $*" >> "$REPORT"
    if command -v "$1" >/dev/null 2>&1; then
        "$@" >> "$REPORT" 2>&1
    else
        echo "[NOT FOUND] command '$1' does not exist" >> "$REPORT"
    fi
}

echo "MVD-diffusion 环境检查报告" > "$REPORT"
echo "生成时间: $(date)" >> "$REPORT"
echo "项目路径: $PROJECT_ROOT" >> "$REPORT"

# ---------- 1. 系统信息 ----------
section "1. 系统信息"
run "内核 / 系统" uname -a
if [ -f /.dockerenv ]; then
    echo "--- 容器检测" >> "$REPORT"
    echo "[INFO] 检测到 /.dockerenv, 当前在 Docker 容器内" >> "$REPORT"
else
    echo "--- 容器检测" >> "$REPORT"
    echo "[INFO] 未检测到 /.dockerenv, 当前在宿主机 (或非 Docker 环境)" >> "$REPORT"
fi
run "当前用户 / HOME" bash -c 'echo "user=$(whoami) HOME=$HOME"'

# ---------- 2. Docker (仅宿主机有意义) ----------
section "2. Docker 镜像与容器 (宿主机上运行才有输出)"
run "docker 版本" docker --version
run "本地镜像" docker images
run "所有容器 (含已停止)" docker ps -a

# ---------- 3. GPU ----------
section "3. GPU"
run "GPU 状态 (失败说明 GPU 未透传或驱动问题)" nvidia-smi

# ---------- 4. CUDA / 编译工具链 ----------
section "4. CUDA 与编译工具链"
run "nvcc (编译 CUDA 扩展必需, 只有 devel 镜像才有)" nvcc --version
run "gcc" gcc --version
run "g++" g++ --version
run "ninja (加速扩展编译)" ninja --version

# ---------- 5. Python / PyTorch ----------
section "5. Python 与 PyTorch"
if [ -z "$PY" ]; then
    echo "[NOT FOUND] 既没有 python 也没有 python3" >> "$REPORT"
else
    echo "使用解释器: $PY ($($PY --version 2>&1))" >> "$REPORT"
    echo "--- PyTorch 状态 (期望 torch 2.1.2, cuda 12.1, available=True)" >> "$REPORT"
    $PY - <<'EOF' >> "$REPORT" 2>&1
try:
    import torch
    print("torch version   :", torch.__version__)
    print("torch cuda      :", torch.version.cuda)
    print("cuda available  :", torch.cuda.is_available())
    print("gpu count       :", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("gpu 0 name      :", torch.cuda.get_device_name(0))
except Exception as e:
    print("[ERROR] import torch failed:", e)
EOF
fi

# ---------- 6. Python 依赖 ----------
section "6. Python 依赖"
run "pip list (关键包)" bash -c "pip list 2>/dev/null | grep -i -E 'torch|open3d|ninja|yaml|tqdm|tensorboard|h5py|numpy|scipy|easydict' || echo '[WARN] pip 不可用或无匹配包'"
run "pip list (完整)" pip list

# ---------- 7. CUDA 扩展 ----------
section "7. CUDA 扩展 (MVD-diffusion 需要)"
echo "--- 检查残留的 .so 是否与当前 Python 版本匹配" >> "$REPORT"
if [ -z "$PY" ]; then
    echo "[SKIP] 无 python 解释器, 跳过扩展检查" >> "$REPORT"
else
    PY_TAG=$($PY -c "import sys; print('cpython-%d%d' % sys.version_info[:2])" 2>/dev/null)
    echo "当前 Python 扩展标签: $PY_TAG" >> "$REPORT"
    find metrics modules -name "*.so" 2>/dev/null | while read -r so; do
        if echo "$so" | grep -q "$PY_TAG"; then
            echo "[OK]      $so" >> "$REPORT"
        else
            echo "[STALE?]  $so  (与 $PY_TAG 不匹配, 可能需要重新编译)" >> "$REPORT"
        fi
    done
    echo "--- 尝试 import 扩展模块 (按真实使用方式: 先 import torch 再加载扩展)" >> "$REPORT"
    $PY - <<'EOF' >> "$REPORT" 2>&1
import torch  # 必须先加载 torch, 扩展的 .so 依赖 libc10 等 torch 动态库

try:
    import emd_cuda
    print("[OK]    import emd_cuda")
except Exception as e:
    print(f"[FAIL]  import emd_cuda: {type(e).__name__}: {e}")

try:
    from metrics.ChamferDistancePytorch.chamfer3D.dist_chamfer_3D import chamfer_3DDist
    _ = chamfer_3DDist()  # JIT 编译缓存存在时直接加载
    print("[OK]    import chamfer_3D (via dist_chamfer_3D)")
except Exception as e:
    print(f"[FAIL]  import chamfer_3D: {type(e).__name__}: {e}")

try:
    from modules.functional.backend import _backend
    print("[OK]    import _pvcnn_backend (JIT 编译成功)")
except Exception as e:
    print(f"[FAIL]  import _pvcnn_backend: {type(e).__name__}: {e}")
EOF
fi

# ---------- 8. 数据集路径 ----------
section "8. 数据集路径"
DATA_ROOT="${MVD_DATA_ROOT:-/data/Dataset}"
echo "MVD_DATA_ROOT=${MVD_DATA_ROOT:-(未设置)}" >> "$REPORT"
echo "使用的 DATA_ROOT=$DATA_ROOT" >> "$REPORT"
for sub in MVP PCN ShapeNetCore.v2.PC15k; do
    if [ -d "$DATA_ROOT/$sub" ]; then
        echo "[OK]      目录存在: $DATA_ROOT/$sub" >> "$REPORT"
    else
        echo "[MISSING] 目录不存在: $DATA_ROOT/$sub" >> "$REPORT"
    fi
done
echo "--- MVP 关键文件 (位于 MVP/raw/ 子目录)" >> "$REPORT"
for f in mvp_train_input.h5 mvp_train_gt_2048pts.h5 mvp_test_input.h5 mvp_test_gt_2048pts.h5; do
    if [ -f "$DATA_ROOT/MVP/raw/$f" ]; then
        echo "[OK]      $DATA_ROOT/MVP/raw/$f" >> "$REPORT"
    elif [ -f "$DATA_ROOT/MVP/$f" ]; then
        echo "[OK]      $DATA_ROOT/MVP/$f" >> "$REPORT"
    else
        echo "[MISSING] $DATA_ROOT/MVP/raw/$f" >> "$REPORT"
    fi
done
echo "--- PCN 关键文件" >> "$REPORT"
for f in train.list test.list train/partial train/complete test/partial test/complete; do
    if [ -e "$DATA_ROOT/PCN/$f" ]; then
        echo "[OK]      $DATA_ROOT/PCN/$f" >> "$REPORT"
    else
        echo "[MISSING] $DATA_ROOT/PCN/$f" >> "$REPORT"
    fi
done

# ---------- 9. 磁盘空间 ----------
section "9. 磁盘空间"
run "项目所在分区" df -h "$PROJECT_ROOT"
run "数据集所在分区" df -h "$DATA_ROOT"

echo ""
echo "检查完成, 报告已保存到: $PROJECT_ROOT/$REPORT"
echo "把这个文件发给我即可。"
