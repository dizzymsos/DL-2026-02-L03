"""Autoencoder convolucional"""
from torch import nn

from src.models.blocks import FEATURES_DIM, ConvDecoder, ConvFeatures


class CAE(nn.Module):
    """x [B, 1, 64, 64] -> z [B, d] -> x_hat [B, 1, 64, 64].

    Se entrena solo con reconstrucción (MSE); la identidad no participa.
    """

    def __init__(self, latent_dim=32):
        super().__init__()
        self.latent_dim = latent_dim
        self.features = ConvFeatures()
        self.to_z = nn.Linear(FEATURES_DIM, latent_dim)
        self.decoder = ConvDecoder(latent_dim)

    def encode(self, x):
        """Código facial z [B, d] que recibe el clasificador."""
        return self.to_z(self.features(x))

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))