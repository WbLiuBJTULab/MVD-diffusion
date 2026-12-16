"""Assemble multi-view partial conditions into a diffusion input tensor.

The diffusion input layout is:

    [partial view 0 ... partial view V-1][MDM view 0 ... MDM view M-1][noised complete]
"""
import torch

from model.diffusion.layout import PointCloudLayout


class ConditionAssembler:
    """Pack/unpack multi-view conditions for the denoising backbone.

    Args:
        layout: a PointCloudLayout describing the input tensor.
    """

    def __init__(self, layout: PointCloudLayout):
        self.layout = layout

    def pack_input(self, partial_views, mdm_views, noised_complete):
        """Pack partial views, MDM views, and noised complete into one tensor.

        Args:
            partial_views: list of tensors, each [B, C, sv_points]. Length must
                equal layout.num_views. Can be empty if num_views == 0.
            mdm_views: list of tensors, each [B, C, sv_points]. Length must
                equal layout.mdm_views. Can be None/empty if MDM is disabled.
            noised_complete: tensor [B, C, noise_length].

        Returns:
            Packed tensor [B, C, total_input_length].
        """
        if self.layout.partial_length > 0:
            assert partial_views is not None and len(partial_views) == self.layout.num_views
            partial = torch.cat(partial_views, dim=-1)
        else:
            partial = None

        if self.layout.mdm_length > 0:
            assert mdm_views is not None and len(mdm_views) == self.layout.mdm_views
            mdm = torch.cat(mdm_views, dim=-1)
        else:
            mdm = None

        return self.layout.assemble_input(partial, mdm, noised_complete)

    def unpack_input(self, data_in):
        """Unpack a diffusion input tensor into partial, MDM, and noised complete.

        Args:
            data_in: tensor [B, C, total_input_length].

        Returns:
            Tuple (partial_region, mdm_region, noised_complete).
            partial_region and mdm_region are None if their lengths are zero.
        """
        return self.layout.split_input(data_in)

    def extract_noised_complete(self, data_in):
        """Extract the noised complete region from the packed input.

        Args:
            data_in: tensor [B, C, total_input_length].

        Returns:
            Tensor [B, C, noise_length].
        """
        return data_in[:, :, self.layout.noise_slice()]

    def build_initial_inference_input(self, partial_views, mdm_views=None, noise=None):
        """Build the initial input for inference sampling.

        Args:
            partial_views: list of tensors [B, C, sv_points] or a single tensor
                [B*V, C, sv_points]. If a single tensor, views are taken along batch.
            mdm_views: list of MDM tensors or None. If None and MDM is enabled,
                random noise is used.
            noise: initial noise for the complete region. If None, sampled from
                a standard normal.

        Returns:
            Initial packed tensor [B, C, total_input_length].
        """
        # Normalize partial_views to a list.
        if isinstance(partial_views, torch.Tensor):
            partial_views = self._split_batch_into_views(partial_views, self.layout.num_views)

        if self.layout.num_views > 0:
            assert partial_views is not None and len(partial_views) == self.layout.num_views
            batch_size = partial_views[0].shape[0]
            device = partial_views[0].device
            channels = partial_views[0].shape[1]
        else:
            raise ValueError("At least one partial view is required for inference")

        if self.layout.mdm_length > 0:
            if mdm_views is None:
                # Fill MDM slots with random noise when none are provided.
                mdm_views = [
                    torch.randn(batch_size, channels, self.layout.sv_points, device=device)
                    for _ in range(self.layout.mdm_views)
                ]
            elif isinstance(mdm_views, torch.Tensor):
                mdm_views = self._split_batch_into_views(mdm_views, self.layout.mdm_views)
        else:
            mdm_views = None

        if noise is None:
            noise_shape = (batch_size, channels, self.layout.noise_length)
            noise = torch.randn(*noise_shape, device=device)

        return self.pack_input(partial_views, mdm_views, noise)

    @staticmethod
    def _split_batch_into_views(tensor, num_views):
        """Split a batched tensor [B*V, C, N] into a list of V tensors [B, C, N]."""
        batch_size = tensor.shape[0] // num_views
        return [tensor[i * batch_size:(i + 1) * batch_size] for i in range(num_views)]
