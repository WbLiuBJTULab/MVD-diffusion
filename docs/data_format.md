# Data Format

MVD-diffusion supports two primary dataset formats: **PCN (.ply)** and **MVP (.h5)**.

## PCN format

Used by `ShapeNetPCNDataset` (`datasets/shapenet.py`).

```text
DATA_ROOT/
├── train.list
├── test.list
├── train/
│   ├── partial/
│   │   └── 03001627/
│   │       ├── model_0.ply
│   │       ├── model_1.ply
│   │       ...
│   │       └── model_7.ply
│   └── complete/
│       └── 03001627/
│           └── model.ply
└── test/
    ├── partial/
    │   └── 03001627/
    │       └── model.ply
    └── complete/
        └── 03001627/
            └── model.ply
```

- `{split}.list` contains one line per model: `{category_id}/{model_id}`.
- Training partial scans: 8 views named `{model_id}_{0..7}.ply`.
- Test/val partial scans: single `{model_id}.ply`.
- Complete scans: `{model_id}.ply`.

Set in config:

```yaml
data:
  dataset: pcn
  dataroot: /path/to/pcn
  category: chair
```

## MVP format

Used by `ShapeNetMVPDataset` (`datasets/shapenet.py`).

```text
DATA_ROOT/
├── mvp_train_input.h5
├── mvp_train_gt_2048pts.h5
├── mvp_test_input.h5
└── mvp_test_gt_2048pts.h5
```

- `incomplete_pcds`: shape `(N_models * 26, N_points, 3)`.
- `complete_pcds`: shape `(N_models, N_points, 3)`.
- `labels`: shape `(N_models * 26,)`.

Set in config:

```yaml
data:
  dataset: mvp
  dataroot: /path/to/mvp
  category: chair
  npoints: 2048
  svpoints: 200
  num_views: 3
```

## GenRe depth format (optional)

For GenRe rendered depth maps, run:

```bash
python convert_cam_params.py --dataroot DATA_DIR --mitsuba_xml_root XML_DIR
```

This generates `*_cam_params.npz` files containing camera intrinsics and extrinsics for each view.
