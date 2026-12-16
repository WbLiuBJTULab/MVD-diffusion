"""Layout description for multi-view point cloud completion inputs.

The 1-D point dimension of the diffusion input is split into three segments:

    [partial views ...][MDM views ...][noised complete ...]

Constrained mode (JMTP enabled, num_views > 0): the noised segment is the
missing part only (npoints - sv_points). Generative mode (JMTP disabled,
num_views == 0): the noised segment is the full cloud (npoints).
"""
import torch


class PointCloudLayout:
    """Describes the point-wise layout of the diffusion input tensor.

    Args:
        num_views: number of single-view partial point clouds used as condition.
        mdm_views: number of views fed into the MDM latent module (0 to disable).
        sv_points: number of points per single-view partial cloud.
        npoints: number of points in the complete (ground-truth) point cloud.

    Attributes:
        num_views, mdm_views, sv_points, npoints: as above.
        partial_length: total length of the partial segment.
        mdm_length: total length of the MDM segment.
        noise_length: length of the noised complete segment.
        total_input_length: length of the concatenated input fed to the backbone.
    """

    def __init__(self, num_views, mdm_views, sv_points, npoints):
        assert num_views >= 0
        assert mdm_views >= 0
        assert sv_points > 0
        assert npoints >= sv_points

        self.num_views = num_views
        self.mdm_views = mdm_views
        self.sv_points = sv_points
        self.npoints = npoints

        self.partial_length = num_views * sv_points
        self.mdm_length = mdm_views * sv_points
        # num_views == 0 means JMTP is disabled (generative mode, full-cloud target).
        self.noise_length = npoints if num_views == 0 else npoints - sv_points

        self.total_input_length = self.partial_length + self.mdm_length + self.noise_length

        self.partial_start = 0
        self.partial_end = self.partial_length

        self.mdm_start = self.partial_end
        self.mdm_end = self.mdm_start + self.mdm_length

        self.noise_start = self.mdm_end
        self.noise_end = self.noise_start + self.noise_length

    @property
    def mdm_enabled(self):
        return self.mdm_views > 0

    def partial_view_slice(self, view_idx):
        """Return the slice for the i-th partial view in the input tensor."""
        assert 0 <= view_idx < self.num_views
        start = self.partial_start + view_idx * self.sv_points
        return slice(start, start + self.sv_points)

    def mdm_view_slice(self, view_idx):
        """Return the slice for the i-th MDM view in the input tensor."""
        assert 0 <= view_idx < self.mdm_views
        start = self.mdm_start + view_idx * self.sv_points
        return slice(start, start + self.sv_points)

    def noise_slice(self):
        """Return the slice for the noised complete segment."""
        return slice(self.noise_start, self.noise_end)

    def partial_region_slice(self):
        """Return the slice covering all partial views."""
        return slice(self.partial_start, self.partial_end)

    def mdm_region_slice(self):
        """Return the slice covering all MDM views."""
        return slice(self.mdm_start, self.mdm_end)

    def split_input(self, data):
        """Split a diffusion input tensor into partial, MDM, and noise segments.

        Args:
            data: tensor of shape [B, C, total_input_length].

        Returns:
            Tuple (partial, mdm, noise) where partial and mdm may be None if their
            lengths are zero.
        """
        partial = data[:, :, self.partial_region_slice()] if self.partial_length > 0 else None
        mdm = data[:, :, self.mdm_region_slice()] if self.mdm_length > 0 else None
        noise = data[:, :, self.noise_slice()]
        return partial, mdm, noise

    def assemble_input(self, partial, mdm, noise):
        """Assemble partial, MDM, and noise segments into a diffusion input tensor.

        Args:
            partial: tensor [B, C, partial_length] or None.
            mdm: tensor [B, C, mdm_length] or None.
            noise: tensor [B, C, noise_length].

        Returns:
            Concatenated tensor [B, C, total_input_length].
        """
        parts = []
        if self.partial_length > 0:
            assert partial is not None
            parts.append(partial)
        if self.mdm_length > 0:
            assert mdm is not None
            parts.append(mdm)
        parts.append(noise)
        return torch.cat(parts, dim=-1)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"num_views={self.num_views}, mdm_views={self.mdm_views}, "
            f"sv_points={self.sv_points}, npoints={self.npoints}, "
            f"total_input_length={self.total_input_length})"
        )
