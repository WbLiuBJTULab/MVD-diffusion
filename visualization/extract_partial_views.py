"""Extract the 26 partial-view point clouds and GT of one test sample from the
raw MVP h5 files into small .pth files for schematic rendering.

The index counts samples of the given category in category-filtered test
order, matching ShapeNetMVPDataset and recon_gt.pth ordering.

Usage:
    python extract_partial_views.py --category airplane --index 13 \
        --input-h5 /data/Dataset/MVP/raw/mvp_test_input.h5 \
        --out airplane13_partial_views.pth --out-gt airplane13_gt.pth
"""
import argparse
import os

import h5py
import numpy as np
import torch

CAT2ID = {
    "airplane": 0, "cabinet": 1, "car": 2, "chair": 3,
    "lamp": 4, "sofa": 5, "table": 6, "vessel": 7,
    "bus": 8, "bed": 9, "bookshelf": 10, "bench": 11,
    "guitar": 12, "motorbike": 13, "skateboard": 14, "pistol": 15,
}
MAX_VIEWS = 26


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="chair", choices=list(CAT2ID))
    parser.add_argument("--index", type=int, default=13,
                        help="index among samples of the category")
    parser.add_argument("--input-h5",
                        default="/data/Dataset/MVP/raw/mvp_test_input.h5")
    parser.add_argument("--gt-h5", default=None,
                        help="default: input-h5 with _input -> _gt_2048pts")
    parser.add_argument("--out", default=None,
                        help="default: {category}{index}_partial_views.pth")
    parser.add_argument("--out-gt", default=None,
                        help="default: {category}{index}_gt.pth")
    args = parser.parse_args()

    gt_h5 = args.gt_h5 or args.input_h5.replace("_input", "_gt_2048pts")
    out = args.out or f"{args.category}{args.index}_partial_views.pth"
    out_gt = args.out_gt or f"{args.category}{args.index}_gt.pth"

    with h5py.File(args.input_h5, "r") as f:
        labels = f["labels"][:]
        sample_labels = labels[::MAX_VIEWS]
        cat_samples = np.where(sample_labels == CAT2ID[args.category])[0]
        sample = cat_samples[args.index]
        # sliced read: only this sample's 26 views are loaded, not the file
        views = f["incomplete_pcds"][sample * MAX_VIEWS:(sample + 1) * MAX_VIEWS]

    with h5py.File(gt_h5, "r") as f:
        complete = f["complete_pcds"][sample]

    torch.save(torch.from_numpy(views.astype(np.float32)), out)
    torch.save(torch.from_numpy(complete.astype(np.float32)), out_gt)
    print(f"{args.category} sample {sample}: views {views.shape} -> {out}, "
          f"gt {complete.shape} -> {out_gt}")


if __name__ == "__main__":
    main()
