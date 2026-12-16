"""ShapeNet point cloud completion datasets.

Supports two formats:
    - PCN-style .ply files (ShapeNetPCNDataset)
    - MVP-style .h5 files (ShapeNetMVPDataset)
"""
import os
import random

import numpy as np
import torch
import torch.utils.data as data
import h5py

from datasets.base import BasePointCloudDataset


def _read_ply_points(path):
    """Read point coordinates from a .ply file (open3d is imported lazily,
    so the MVP (.h5) path does not require it)."""
    import open3d as o3d
    pc = o3d.io.read_point_cloud(path)
    return np.array(pc.points, np.float32)


class ShapeNetPCNDataset(BasePointCloudDataset):
    """ShapeNet dataset in PCN format.

    Directory layout:
        {dataroot}/{split}.list
        {dataroot}/{split}/partial/{cat}/{model}_{0..max_views-1}.ply   (train)
        {dataroot}/{split}/partial/{cat}/{model}.ply                     (test/val)
        {dataroot}/{split}/complete/{cat}/{model}.ply
    """

    CAT2ID = {
        "airplane": "02691156",
        "cabinet": "02933112",
        "car": "02958343",
        "chair": "03001627",
        "lamp": "03636649",
        "sofa": "04256520",
        "table": "04379243",
        "vessel": "04530566",
        # aliases
        "boat": "04530566",
        "couch": "04256520",
        "dresser": "02933112",
        "watercraft": "04530566",
        # unseen
        "bus": "02924116",
        "bed": "02818832",
        "bookshelf": "02871439",
        "bench": "02828884",
        "guitar": "03467517",
        "motorbike": "03790512",
        "skateboard": "04225987",
        "pistol": "03948459",
    }

    def __init__(self, dataroot, split, category, npoints, svpoints, num_views=3, MDM_views=3, max_views=8):
        super().__init__(dataroot, split, category, npoints, svpoints, num_views=num_views)
        self.max_views = max_views
        self.num_views = min(max(num_views, MDM_views), self.max_views)
        self.partial_paths, self.complete_paths = self._load_data()
        self.mean, self.std = self._compute_mean_std()

    def _load_data(self):
        with open(os.path.join(self.dataroot, '{}.list').format(self.split), 'r') as f:
            lines = f.read().splitlines()

        if self.category != 'all':
            lines = list(filter(lambda x: x.startswith(self.CAT2ID[self.category]), lines))

        partial_paths, complete_paths = [], []
        for line in lines:
            category, model_id = line.split('/')
            if self.split == 'train':
                partial_paths.append(os.path.join(
                    self.dataroot, self.split, 'partial', category, model_id + '_{}.ply'))
            else:
                partial_paths.append(os.path.join(
                    self.dataroot, self.split, 'partial', category, model_id + '.ply'))
            complete_paths.append(os.path.join(
                self.dataroot, self.split, 'complete', category, model_id + '.ply'))

        return partial_paths, complete_paths

    def _compute_mean_std(self):
        complete_points = []
        print("Calculating dataset statistics ...")
        for path in self.complete_paths:
            pc = self.read_point_cloud(path)
            complete_points.append(pc)
        complete_points = np.stack(complete_points, axis=0)
        complete_mean = complete_points.reshape(-1, 3).mean(axis=0).reshape(1, 3)
        complete_std = complete_points.reshape(-1).std(axis=0).reshape(1, 1)
        print(f"Complete Mean: {complete_mean}, Complete Std: {complete_std}")
        return complete_mean, complete_std

    def read_point_cloud(self, path):
        return _read_ply_points(path)

    def __len__(self):
        return len(self.complete_paths)

    def __getitem__(self, index):
        if self.split == 'train':
            view_indices = np.random.choice(self.max_views, self.num_views, replace=False)
            view_data = []
            for i in view_indices:
                partial_pc = self.random_sample(
                    self.read_point_cloud(self.partial_paths[index].format(i)), self.svpoints)
                view_data.append(torch.from_numpy(partial_pc))
            views_tensor = torch.stack(view_data, dim=0)
        else:
            partial_pc = self.random_sample(
                self.read_point_cloud(self.partial_paths[index]), self.svpoints)
            views_tensor = torch.from_numpy(partial_pc).unsqueeze(0)

        complete_pc = self.random_sample(
            self.read_point_cloud(self.complete_paths[index]), self.npoints)
        complete_tensor = torch.from_numpy(complete_pc)

        return {
            'partial_point': views_tensor,
            'complete_point': complete_tensor,
            'idx': index,
            'metadata': {
                'complete_mean': self.mean.reshape(1, 1, -1),
                'complete_std': self.std.reshape(1, 1, -1),
            }
        }


class ShapeNetMVPDataset(BasePointCloudDataset):
    """MVP (Multi-View Partial) dataset in HDF5 format.

    Files:
        mvp_train_input.h5, mvp_train_gt_{npoints}pts.h5
        mvp_test_input.h5,  mvp_test_gt_{npoints}pts.h5

    Each sample contains max_views (default 26) incomplete point clouds.
    """

    CAT2ID = {
        "airplane": 0, "cabinet": 1, "car": 2, "chair": 3,
        "lamp": 4, "sofa": 5, "table": 6, "vessel": 7,
        # unseen
        "bus": 8, "bed": 9, "bookshelf": 10, "bench": 11,
        "guitar": 12, "motorbike": 13, "skateboard": 14, "pistol": 15,
    }

    def __init__(self, dataroot, split, category, npoints, svpoints, num_views=3, MDM_views=3,
                 max_views=26, novel_input=False, novel_input_only=False):
        super().__init__(dataroot, split, category, npoints, svpoints, num_views=num_views)
        self.max_views = max_views
        self.num_views = min(max(num_views, MDM_views), self.max_views)
        self.category_id = self.CAT2ID.get(self.category, -1)

        if split == 'train':
            self.input_path = os.path.join(dataroot, 'mvp_train_input.h5')
            self.gt_path = os.path.join(dataroot, f'mvp_train_gt_{npoints}pts.h5')
        else:
            self.input_path = os.path.join(dataroot, 'mvp_test_input.h5')
            self.gt_path = os.path.join(dataroot, f'mvp_test_gt_{npoints}pts.h5')

        with h5py.File(self.input_path, 'r') as input_file:
            self.input_data = np.array(input_file['incomplete_pcds'])
            self.labels = np.array(input_file['labels'])
            self.novel_input_data = np.array(input_file['novel_incomplete_pcds'])
            self.novel_labels = np.array(input_file['novel_labels'])

        with h5py.File(self.gt_path, 'r') as gt_file:
            self.gt_data = np.array(gt_file['complete_pcds'])
            self.novel_gt_data = np.array(gt_file['novel_complete_pcds'])

        if novel_input_only:
            self.input_data = self.novel_input_data
            self.gt_data = self.novel_gt_data
            self.labels = self.novel_labels
        elif novel_input:
            self.input_data = np.concatenate((self.input_data, self.novel_input_data), axis=0)
            self.gt_data = np.concatenate((self.gt_data, self.novel_gt_data), axis=0)
            self.labels = np.concatenate((self.labels, self.novel_labels), axis=0)

        if self.category != 'all':
            self._filter_by_category(self.category_id)

        print(f"Input data shape: {self.input_data.shape}")
        print(f"GT data shape: {self.gt_data.shape}")
        print(f"Labels shape: {self.labels.shape}")
        self.len = self.input_data.shape[0]

    def _filter_by_category(self, target_label):
        sample_labels = self.labels[::self.max_views]
        sample_mask = sample_labels == target_label

        self.gt_data = self.gt_data[sample_mask]
        self.input_data = self.input_data[sample_mask.repeat(self.max_views)]
        self.labels = self.labels[sample_mask.repeat(self.max_views)]

        if self.novel_input_data.size > 0:
            novel_sample_labels = self.novel_labels[::self.max_views]
            novel_sample_mask = novel_sample_labels == target_label
            self.novel_input_data = self.novel_input_data[novel_sample_mask.repeat(self.max_views)]
            self.novel_labels = self.novel_labels[novel_sample_mask.repeat(self.max_views)]
            self.novel_gt_data = self.novel_gt_data[novel_sample_mask]

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        object_index = index // self.max_views
        view_index = index % self.max_views

        if self.split == 'train':
            sequential_partial_pc = self.random_sample(self.input_data[index], self.svpoints)
            sequential_partial_tensor = torch.from_numpy(sequential_partial_pc).float()

            available_views = list(set(range(self.max_views)) - {view_index})
            random_views = np.random.choice(available_views, self.num_views - 1, replace=False)

            view_data = [sequential_partial_tensor]
            for i in random_views:
                partial_pc = self.random_sample(
                    self.input_data[object_index * self.max_views + i], self.svpoints)
                partial_tensor = torch.from_numpy(partial_pc).float()
                view_data.append(partial_tensor)
            views_tensor = torch.stack(view_data, dim=0)
        else:
            partial_pc = self.random_sample(self.input_data[index], self.svpoints)
            views_tensor = torch.from_numpy(partial_pc).unsqueeze(0).float()

        complete_pc = self.random_sample(self.gt_data[object_index], self.npoints)
        complete_tensor = torch.from_numpy(complete_pc).float()

        return {
            'partial_point': views_tensor,
            'complete_point': complete_tensor,
            'idx': object_index,
            'metadata': {
                'label': int(self.labels[index]),
                'view_idx': view_index,
            }
        }
