"""Autoencoder adversarial convolucional"""
import itertools

import torch
from torch import nn

from src.models.cae import CAE


class LatentDiscriminator(nn.Module):
    """MLP que recibe un vector z [B, d] y entrega un logit [B, 1] (A13).

    Distingue muestras del prior (etiqueta 1) de códigos E(x) (etiqueta 0).
    No clasifica identidades.
    """

    def __init__(self, latent_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, z):
        return self.net(z)


class CAAE(CAE):
    """CAE (encoder E + decoder G) más un discriminador latente D.

    E y G son los mismos del CAE: encode, decode y forward se heredan.
    El entrenamiento usa tres optimizadores (se arman en training/):
      - autoencoder_parameters(): E + G, fase de reconstrucción (A14)
      - discriminator.parameters(): D, fase del discriminador (A15)
      - encoder_parameters(): solo E, fase adversarial (A16)
    """

    def __init__(self, latent_dim=32, disc_hidden=64):
        super().__init__(latent_dim)
        self.discriminator = LatentDiscriminator(latent_dim, disc_hidden)

    def encoder_parameters(self):
        return itertools.chain(self.features.parameters(), self.to_z.parameters())

    def autoencoder_parameters(self):
        return itertools.chain(self.encoder_parameters(), self.decoder.parameters())

    def sample_prior(self, n, device=None):
        """Muestras del prior N(0, I) con forma [n, d] (A13)."""
        return torch.randn(n, self.latent_dim, device=device)