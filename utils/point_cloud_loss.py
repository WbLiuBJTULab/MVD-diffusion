"""Pure-PyTorch point cloud losses for optional training constraints.

These implementations intentionally avoid importing CUDA extensions so that the
optional completion-result loss can be enabled even when the metric CUDA
extensions are unavailable.
"""
import torch
import torch.nn.functional as F


def _ensure_last_dim_coords(x, name='tensor'):
    """Ensure x is [B, N, C] regardless of whether input was [B, C, N]."""
    if x.dim() != 3:
        raise ValueError(f"{name} must be 3-D, got shape {x.shape}")
    if x.shape[1] == 3 and x.shape[2] != 3:
        # Likely [B, 3, N]
        return x.transpose(1, 2)
    return x


def chamfer_distance(pred, target, batch_reduction='mean', point_reduction='mean'):
    """Bidirectional Chamfer Distance implemented in pure PyTorch.

    Args:
        pred: tensor [B, N_pred, C] or [B, C, N_pred].
        target: tensor [B, N_target, C] or [B, C, N_target].
        batch_reduction: 'mean' | 'sum' | 'none'.
        point_reduction: 'mean' | 'sum' | 'none'.

    Returns:
        Scalar tensor if batch_reduction != 'none', otherwise [B] tensor.
    """
    pred = _ensure_last_dim_coords(pred, 'pred')
    target = _ensure_last_dim_coords(target, 'target')

    # pairwise distances: [B, N_pred, N_target]
    dist = torch.cdist(pred, target, p=2)

    # nearest neighbor distances
    pred_to_target = dist.min(dim=2)[0]  # [B, N_pred]
    target_to_pred = dist.min(dim=1)[0]  # [B, N_target]

    if point_reduction == 'mean':
        pred_to_target = pred_to_target.mean(dim=1)
        target_to_pred = target_to_pred.mean(dim=1)
    elif point_reduction == 'sum':
        pred_to_target = pred_to_target.sum(dim=1)
        target_to_pred = target_to_pred.sum(dim=1)
    elif point_reduction != 'none':
        raise ValueError(f"Unknown point_reduction: {point_reduction}")

    loss = pred_to_target + target_to_pred

    if batch_reduction == 'mean':
        return loss.mean()
    elif batch_reduction == 'sum':
        return loss.sum()
    elif batch_reduction == 'none':
        return loss
    else:
        raise ValueError(f"Unknown batch_reduction: {batch_reduction}")


def completion_result_loss(pred, target, loss_type='cd'):
    """Compute a geometric loss between predicted and target complete point clouds.

    Args:
        pred: [B, N, 3] or [B, 3, N].
        target: [B, N, 3] or [B, 3, N].
        loss_type: 'cd' for Chamfer Distance. 'emd' is reserved for future
            Sinkhorn / auction-based approximations.

    Returns:
        Scalar loss tensor.
    """
    loss_type = loss_type.lower()
    if loss_type == 'cd':
        return chamfer_distance(pred, target)
    elif loss_type == 'emd':
        raise NotImplementedError(
            "EMD training loss is not implemented yet. Use 'cd' instead."
        )
    else:
        raise ValueError(f"Unknown completion result loss type: {loss_type}")
