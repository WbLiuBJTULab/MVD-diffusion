"""Dataset factory and dataloader builders."""
import torch

from datasets.shapenet import ShapeNetPCNDataset, ShapeNetMVPDataset


def build_dataset(cfg, split='train'):
    """Build a dataset according to config.

    Args:
        cfg: configuration EasyDict.
        split: 'train', 'valid', 'test'.

    Returns:
        torch.utils.data.Dataset instance.
    """
    dataset_type = cfg.data.dataset.lower()
    common_kwargs = dict(
        dataroot=cfg.data.dataroot,
        split=split,
        category=cfg.data.category,
        npoints=cfg.data.npoints,
        svpoints=cfg.data.svpoints,
        num_views=cfg.data.num_views,
    )
    # max_views=None means "use the dataset's built-in default".
    if cfg.data.get('max_views') is not None:
        common_kwargs['max_views'] = cfg.data.max_views

    if dataset_type == 'pcn':
        mdm_views = cfg.mdm.views if cfg.mdm.enabled else 0
        return ShapeNetPCNDataset(**common_kwargs, MDM_views=mdm_views)
    elif dataset_type == 'mvp':
        mdm_views = cfg.mdm.views if cfg.mdm.enabled else 0
        return ShapeNetMVPDataset(**common_kwargs, MDM_views=mdm_views)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def build_dataloader(dataset, cfg, split='train', shuffle=None, drop_last=None):
    """Build a DataLoader for the given dataset and split.

    Args:
        dataset: torch.utils.data.Dataset.
        cfg: configuration EasyDict.
        split: 'train' or 'test'.
        shuffle: override shuffle behavior. Default True for train.
        drop_last: override drop_last behavior. Default True for train.

    Returns:
        DataLoader (and sampler if distributed).
    """
    is_train = split == 'train'
    if shuffle is None:
        shuffle = is_train
    if drop_last is None:
        drop_last = is_train

    distribution_type = cfg.distributed.distribution_type
    sampler = None

    if distribution_type == 'multi':
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=cfg.distributed.world_size,
            rank=cfg.distributed.rank,
            shuffle=shuffle,
        )
        shuffle = False

    batch_size = cfg.train.bs if is_train else cfg.test.bs

    if is_train:
        num_workers = cfg.data.workers
    else:
    # Test loaders default to 0 workers because containers often have a tiny
    # /dev/shm; override with data.test_workers if needed.
        num_workers = cfg.data.get('test_workers', 0)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=False,
    )
    return loader, sampler
