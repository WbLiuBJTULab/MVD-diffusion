"""Head that decodes backbone features (plus optional MDM features) into 3-D coordinates."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones.pvcnn2 import create_mlp_components


class PointCloudCompletionHead(nn.Module):
    """Decode fused features into a completed point cloud.

    Args:
        in_channels: number of feature channels produced by the backbone.
        out_channels: number of output coordinate dimensions (usually 3).
        mdm_channels: number of channels in the MDM feature map. If 0 or None,
            MDM is disabled.
        width_multiplier: channel width multiplier.
    """

    def __init__(self, in_channels, out_channels=3, mdm_channels=None, width_multiplier=1):
        super().__init__()
        self.mdm_channels = mdm_channels if mdm_channels is not None else 0
        self.fusion_conv = None
        if self.mdm_channels > 0:
            # Align MDM feature channels with backbone features, then fuse.
            self.fusion_conv = nn.Conv1d(
                in_channels + mdm_channels, in_channels, 1
            )

        layers, _ = create_mlp_components(
            in_channels=in_channels,
            out_channels=[128, 0.5, out_channels],
            classifier=True,
            dim=2,
            width_multiplier=width_multiplier,
        )
        self.classifier = nn.Sequential(*layers)

    def forward(self, backbone_features, mdm_features=None):
        """Decode features into coordinates.

        Args:
            backbone_features: [B, in_channels, N].
            mdm_features: optional [B, mdm_channels, N_mdm].

        Returns:
            Coordinates [B, out_channels, N].
        """
        if self.mdm_channels > 0:
            assert mdm_features is not None
            # Upsample MDM feature map to backbone length before fusion.
            if mdm_features.shape[-1] != backbone_features.shape[-1]:
                mdm_features = F.interpolate(
                    mdm_features,
                    size=backbone_features.shape[-1],
                    mode='linear',
                    align_corners=False,
                )
            features = torch.cat([backbone_features, mdm_features], dim=1)
            features = self.fusion_conv(features)
        else:
            assert mdm_features is None
            features = backbone_features

        return self.classifier(features)
