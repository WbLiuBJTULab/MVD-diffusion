#! /bin/bash
## GenRe 数据检查：收集 PC15k 完整点云、20 视角深度图和相机参数状态。
## 在项目根目录运行：bash scripts/check_genre_data.sh
## 报告：genre_data_check_<主机名>_<时间戳>.txt
## 同时更新固定链接：genre_data_check_latest.txt

set +e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

REPORT="genre_data_check_$(hostname)_$(date +%Y%m%d_%H%M%S).txt"
DATA_ROOT="${GENRE_DATA_ROOT:-/data/Dataset}"
PC_ROOT="${GENRE_PC_ROOT:-$DATA_ROOT/ShapeNetCore.v2.PC15k}"
VIEW_ROOT="${GENRE_VIEW_ROOT:-$DATA_ROOT/shapenet_cars_chairs_planes_20views}"

if command -v python >/dev/null 2>&1; then
    PY=python
elif command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    PY=""
fi

export DATA_ROOT PC_ROOT VIEW_ROOT
export PYTHONIOENCODING=UTF-8

{
    echo "MVD-diffusion GenRe 数据检查报告"
    echo "生成时间: $(date)"
    echo "项目路径: $PROJECT_ROOT"
    echo "DATA_ROOT=$DATA_ROOT"
    echo "PC_ROOT=$PC_ROOT"
    echo "VIEW_ROOT=$VIEW_ROOT"

    if [ -z "$PY" ]; then
        echo "[FAIL] 找不到 python 或 python3，无法检查 NPY/NPZ 文件。"
    else
        echo "Python: $($PY --version 2>&1)"
        "$PY" - <<'PY'
import os
import traceback
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ['DATA_ROOT'])
PC_ROOT = Path(os.environ['PC_ROOT'])
VIEW_ROOT = Path(os.environ['VIEW_ROOT'])
CATEGORIES = {
    'airplane': '02691156',
    'car': '02958343',
    'chair': '03001627',
}


def section(title):
    print('\n' + '=' * 72)
    print(title)
    print('=' * 72)


def show_dir(path, limit=60):
    print(f'--- {path}')
    if not path.is_dir():
        print('[MISSING] 目录不存在')
        return
    entries = sorted(path.iterdir(), key=lambda p: p.name)
    print(f'[OK] 子项数量: {len(entries)}')
    for p in entries[:limit]:
        kind = 'dir ' if p.is_dir() else 'file'
        print(f'  {kind}  {p.name}')
    if len(entries) > limit:
        print(f'  ... 其余 {len(entries) - limit} 项省略')


def show_candidates(token):
    print(f'--- 在 {DATA_ROOT} 下查找名称包含 {token!r} 的目录（最多两层）')
    if not DATA_ROOT.is_dir():
        print('[SKIP] 数据根目录不存在')
        return
    matches = []
    for pattern in ('*', '*/*'):
        for p in DATA_ROOT.glob(pattern):
            if p.is_dir() and token in p.name.lower():
                matches.append(p)
    if not matches:
        print('[NOT FOUND] 未找到候选目录')
    for p in sorted(set(matches)):
        print(f'  {p}')


def inspect_npy(path):
    try:
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        print(f'  样本: {path}')
        print(f'  shape={arr.shape}, dtype={arr.dtype}')
        if arr.size <= 16:
            print(f'  values={np.asarray(arr).tolist()}')
    except Exception as exc:
        print(f'  [FAIL] 无法读取 {path}: {type(exc).__name__}: {exc}')


section('1. 数据根目录与候选路径')
show_dir(DATA_ROOT)
if not PC_ROOT.is_dir():
    show_candidates('pc15k')
    show_candidates('shapenetcore')
if not VIEW_ROOT.is_dir():
    show_candidates('20views')
    show_candidates('genre')

section('2. PC15k 完整点云')
print(f'PC_ROOT={PC_ROOT}')
for category, synset in CATEGORIES.items():
    print(f'\n[{category} / {synset}]')
    for split in ('train', 'val', 'test'):
        split_dir = PC_ROOT / synset / split
        files = sorted(split_dir.glob('*.npy')) if split_dir.is_dir() else []
        print(f'  {split:5s}: {len(files)} 个 NPY；目录={split_dir}')
        if files:
            inspect_npy(files[0])

section('3. GenRe 20 视角文件')
print(f'VIEW_ROOT={VIEW_ROOT}')
for category, synset in CATEGORIES.items():
    print(f'\n[{category} / {synset}]')
    category_dir = VIEW_ROOT / synset
    if not category_dir.is_dir():
        print(f'  [MISSING] {category_dir}')
        continue
    models = sorted((p for p in category_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    print(f'  模型目录数: {len(models)}')
    if not models:
        continue

    complete = 0
    incomplete = []
    for model in models:
        names = [p.name for p in model.iterdir() if p.is_file()]
        n_depth = sum(name.endswith('_depth.png') for name in names)
        n_range = sum(name.endswith('.npy') for name in names)
        n_cam = sum(name.endswith('_cam_params.npz') for name in names)
        if n_depth >= 20 and n_range >= 20 and n_cam >= 20:
            complete += 1
        elif len(incomplete) < 10:
            incomplete.append((model.name, n_depth, n_range, n_cam))
    print(f'  深度/深度范围/相机均不少于 20 个的模型: {complete}/{len(models)}')
    if incomplete:
        print('  不完整模型示例（model, depth.png, range.npy, cam.npz）:')
        for row in incomplete:
            print(f'    {row}')

    sample = models[0]
    print(f'  抽查模型: {sample}')
    files = sorted(p for p in sample.iterdir() if p.is_file())
    for p in files[:18]:
        print(f'    {p.name}')
    if len(files) > 18:
        print(f'    ... 其余 {len(files) - 18} 个文件省略')

    range_files = sorted(sample.glob('*.npy'))
    cam_files = sorted(sample.glob('*_cam_params.npz'))
    if range_files:
        inspect_npy(range_files[0])
    if cam_files:
        try:
            with np.load(cam_files[0], allow_pickle=False) as data:
                print(f'  相机样本: {cam_files[0]}')
                print(f'  keys={list(data.keys())}')
                for key in data.keys():
                    print(f'    {key}: shape={data[key].shape}, dtype={data[key].dtype}')
                if 'intr' in data:
                    print(f'    intr=\n{data["intr"]}')
        except Exception as exc:
            print(f'  [FAIL] 无法读取相机文件: {type(exc).__name__}: {exc}')

section('4. XML 与缓存线索')
for path in (
    VIEW_ROOT / 'genre-xml_v2',
    VIEW_ROOT.parent / 'genre-xml_v2',
    PC_ROOT.parent / 'cache' / 'svpoints',
):
    if path.exists():
        print(f'[OK] {path}')
    else:
        print(f'[INFO] 不存在: {path}')

def summarize_view_category(category_dir):
    models = sorted((p for p in category_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    print(f'  [发现类别目录] {category_dir}；模型数={len(models)}')
    if not models:
        return
    complete = 0
    incomplete = []
    for model in models:
        names = [p.name for p in model.iterdir() if p.is_file()]
        counts = (
            sum(name.endswith('_depth.png') for name in names),
            sum(name.endswith('.npy') for name in names),
            sum(name.endswith('_cam_params.npz') for name in names),
        )
        if min(counts) >= 20:
            complete += 1
        elif len(incomplete) < 3:
            incomplete.append((model.name, *counts))
    print(f'    三类视角文件均不少于 20 个: {complete}/{len(models)}')
    for row in incomplete:
        print(f'    不完整示例（model, depth, range, cam）: {row}')
    sample_files = sorted(p.name for p in models[0].iterdir() if p.is_file())
    print(f'    首模型={models[0].name}，文件样本={sample_files[:10]}')


def discover_candidate(root):
    show_dir(root, limit=25)
    if not root.is_dir() or root == VIEW_ROOT:
        return
    found = {synset: [] for synset in CATEGORIES.values()}
    depth_examples = []
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        depth = len(current.relative_to(root).parts)
        if depth >= 3:
            dirnames[:] = []
        if current.name in found:
            found[current.name].append(current)
        if len(depth_examples) < 5:
            for name in sorted(filenames):
                if name.endswith('_depth.png'):
                    depth_examples.append(current / name)
                    if len(depth_examples) >= 5:
                        break
    for synset, paths in found.items():
        for path in paths[:3]:
            summarize_view_category(path)
    print('  深度图路径示例:')
    if not depth_examples:
        print('    [NOT FOUND] 三层以内未发现 *_depth.png')
    for path in depth_examples:
        print(f'    {path}')


section('5. 其他候选目录中的视图数据定位')
for candidate in (
    DATA_ROOT / 'Trainval',
    DATA_ROOT / 'Test',
    DATA_ROOT / 'smallsize_date',
    DATA_ROOT / 'shapenet_unseen',
    DATA_ROOT / 'training_xml',
):
    discover_candidate(candidate)

print('\n检查执行完毕。本报告只读取目录和 NPY/NPZ 元数据，不修改数据集。')
PY
        echo "Python 检查退出码: $?"
    fi
} > "$REPORT" 2>&1

ln -sf "$REPORT" "$PROJECT_ROOT/genre_data_check_latest.txt"

echo "GenRe 数据检查完成。"
echo "报告: $PROJECT_ROOT/$REPORT"
echo "固定链接: $PROJECT_ROOT/genre_data_check_latest.txt"
echo "请下载 genre_data_check_latest.txt 发回。"
