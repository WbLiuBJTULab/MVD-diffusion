"""Base dataset interface for point cloud completion."""
from torch.utils.data import Dataset


class BasePointCloudDataset(Dataset):
    """Abstract base class for point cloud completion datasets.

    All subclasses must return a dictionary with the following keys:
        - partial_point: torch.Tensor of shape (V, svpoints, 3)
        - complete_point: torch.Tensor of shape (npoints, 3)
        - idx: int or object identifier
        - metadata: dict with optional information (mean, std, label, view_idx, etc.)

    Training vs testing view count is controlled by `split`:
        - train: return `num_views` partial point clouds
        - test/valid: return a single partial point cloud with view dim 1
    """

    def __init__(self, dataroot, split, category, npoints, svpoints, num_views=3):
        if split not in ('train', 'valid', 'test', 'test_novel'):
            raise ValueError(f"Unknown split: {split}")

        self.dataroot = dataroot
        self.split = split
        self.category = category
        self.npoints = npoints
        self.svpoints = svpoints
        self.num_views = num_views

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, index):
        raise NotImplementedError

    @staticmethod
    def random_sample(pc, n):
        """Randomly sample or repeat points to exactly n points."""
        import numpy as np
        idx = np.random.permutation(pc.shape[0])
        if idx.shape[0] < n:
            idx = np.concatenate([idx, np.random.randint(pc.shape[0], size=n - pc.shape[0])])
        return pc[idx[:n]]
