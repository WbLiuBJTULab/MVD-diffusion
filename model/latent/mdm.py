"""Multi-view Dependency Module (MDM) latent feature extractor.

This module encodes a set of MDM views (a partial point cloud segment) into a
latent feature map that can be fused with the denoising backbone output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import STN3d, PointNetfeat


class MDMEncoder(nn.Module):
    """PointNet-based VAE encoder for MDM views."""

    def __init__(self, latent_dims, feature_transform=False, dropout=0.3):
        super().__init__()
        self.feature_transform = feature_transform
        self.feat = PointNetfeat(global_feat=True, feature_transform=feature_transform)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, latent_dims)
        self.fc4 = nn.Linear(256, latent_dims)
        self.dropout = nn.Dropout(p=dropout)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.relu = nn.ReLU()
        self.kl_loss = 0

    def forward(self, x):
        x, _, _ = self.feat(x)
        x = F.relu(self.bn1(self.fc1(x)))
        # fc -> bn -> relu -> dropout (dropout after BN keeps BN statistics valid).
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        mu = self.fc3(x)
        logvar = self.fc4(x)
        # Clamp logvar so exp(logvar/2) stays finite on out-of-distribution inputs.
        logvar = torch.clamp(logvar, -30., 10.)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        # Standard VAE KL divergence per sample, summed over latent dims.
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        self.kl_loss = kl  # kept for backward compatibility; prefer the returned kl
        return z, kl, mu


class MDMDecoder(nn.Module):
    """Decoder that maps MDM latent code to a feature map."""

    def __init__(self, latent_dims, sv_points, output_channels=64, dropout=0.3):
        super().__init__()
        self.sv_points = sv_points
        self.output_channels = output_channels
        hidden_dims = [256, 512, 1024, 2048, 4096]
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        in_dim = latent_dims
        for hidden_dim in hidden_dims:
            self.layers.append(nn.Linear(in_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
            in_dim = hidden_dim
        self.output_layer = nn.Linear(hidden_dims[-1], output_channels * sv_points)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, z):
        x = z
        for i, (linear, bn) in enumerate(zip(self.layers, self.bns)):
            x = linear(x)
            x = bn(x)
            x = F.relu(x)
            if i == 0:
                x = self.dropout(x)
        x = self.output_layer(x)
        # No activation on the output: a ReLU here can dead-collapse the decoder to zero.
        return x.reshape(-1, self.output_channels, self.sv_points)


class MDMLatentModule(nn.Module):
    """VAE that encodes MDM views and decodes them to a feature map.

    Args:
        latent_dims: dimension of the latent code.
        sv_points: number of points in the decoded feature map.
        output_channels: number of feature channels in the decoded map.
        encoder_dropout: dropout in the encoder MLP.
        decoder_dropout: dropout in the decoder MLP.
        encoder_feature_transform: whether to use PointNet feature transform.
    """

    def __init__(self, latent_dims, sv_points, output_channels=64,
                 encoder_dropout=0.3, decoder_dropout=0.3,
                 encoder_feature_transform=False, recon_points=0):
        super().__init__()
        self.encoder = MDMEncoder(
            latent_dims,
            feature_transform=encoder_feature_transform,
            dropout=encoder_dropout,
        )
        self.decoder = MDMDecoder(
            latent_dims,
            sv_points,
            output_channels=output_channels,
            dropout=decoder_dropout,
        )
        self.output_channels = output_channels
        # Optional cross-view reconstruction head; reads the decoder output
        # (the tensor fed to the denoiser) rather than z.
        self.recon_points = recon_points
        self.recon_head = None
        if recon_points > 0:
            feat_dim = output_channels * sv_points
            self.recon_head = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.ReLU(),
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, recon_points * 3),
            )

    def forward(self, x, with_recon=False, use_mu=False):
        z, kl, mu = self.encoder(x)
        # Return kl and mu alongside the features (DataParallel-safe); mu is
        # used for training-time health monitoring. use_mu conditions on the
        # posterior mean instead of a sampled z.
        if use_mu:
            z = mu
        features = self.decoder(z)
        if with_recon:
            assert self.recon_head is not None, \
                'with_recon requires mdm.vae.recon_points > 0'
            pred = self.recon_head(
                features.reshape(features.shape[0], -1))
            pred = pred.reshape(-1, self.recon_points, 3)
            return features, kl, mu, pred
        return features, kl, mu

    def get_kl_loss(self):
        """Return per-sample KL loss from the last forward (unwrapped modules
        only; prefer the kl returned by forward())."""
        return self.encoder.kl_loss
